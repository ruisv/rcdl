// SPDX-License-Identifier: Apache-2.0
//
// CPU kernels of the operators that move values about by index (gathers,
// scatters, TopK, ...) and of the less common arithmetic ones. float32 as in
// cpu_ops.cc: indices and integers are exact in it.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>

#include "cpu_ops.h"
#include "rcdl/core/status.h"

namespace rcdl::npu::cpu {

using mpack::Value;

namespace {

[[noreturn]] void fail(const std::string& m) { throw Error(-1, "RCDL npu cpu: " + m); }

Shape strides(const Shape& s) {
  Shape t(s.size(), 1);
  for (size_t k = s.size(); k-- > 1;) t[k - 1] = t[k] * s[k];
  return t;
}

int64_t product(const Shape& s, size_t a, size_t b) {
  int64_t n = 1;
  for (size_t k = a; k < b; ++k) n *= s[k];
  return n;
}

template <typename F>
Kernel each(Tensor* x, Tensor* y, F f) {
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    for (size_t k = 0, n = y->numel(); k < n; ++k) Y[k] = f(X[k]);
  };
}

/// y[k] = f(a, b) with both broadcast to y's shape.
template <typename F>
Kernel bcast(Tensor* a, Tensor* b, Tensor* y, F f) {
  const Shape out = y->shape;
  auto spread = [&](const Shape& s) {
    Shape st = strides(s), r(out.size(), 0);
    const size_t d = out.size() - s.size();
    for (size_t k = 0; k < s.size(); ++k) r[d + k] = s[k] == 1 ? 0 : st[k];
    return r;
  };
  const Shape sa = spread(a->shape), sb = spread(b->shape), so = strides(out);
  return [=] {
    const float *A = a->ptr(), *B = b->ptr();
    float* Y = y->ptr();
    for (int64_t k = 0, n = int64_t(y->numel()); k < n; ++k) {
      int64_t ia = 0, ib = 0, r = k;
      for (size_t d = 0; d < out.size(); ++d) {
        const int64_t i = r / so[d];
        r %= so[d];
        ia += i * sa[d];
        ib += i * sb[d];
      }
      Y[k] = f(A[ia], B[ib]);
    }
  };
}

float reduced(const std::string& how, float old, float v) {
  if (how == "add") return old + v;
  if (how == "mul") return old * v;
  if (how == "max") return std::max(old, v);
  if (how == "min") return std::min(old, v);
  return v;
}

Kernel scatterElements(const Value& n, Tensor* x, Tensor* ind, Tensor* up, Tensor* y) {
  const size_t axis = size_t(n["axis"].asInt());
  const std::string how = n["reduction"].asStr();
  const Shape sx = strides(x->shape), si = strides(ind->shape);
  return [=] {
    std::memmove(y->ptr(), x->ptr(), x->numel() * sizeof(float));
    const float *I = ind->ptr(), *U = up->ptr();
    float* Y = y->ptr();
    for (int64_t k = 0, m = int64_t(ind->numel()); k < m; ++k) {
      int64_t o = 0, r = k;
      for (size_t d = 0; d < si.size(); ++d) {
        int64_t i = r / si[d];
        r %= si[d];
        if (d == axis) {
          i = int64_t(I[k]);
          if (i < 0) i += x->shape[d];
          if (i < 0 || i >= x->shape[d]) fail("ScatterElements: an index out of range");
        }
        o += i * sx[d];
      }
      Y[o] = reduced(how, Y[o], U[k]);
    }
  };
}

/// ScatterND (write) and GatherND (read): `ind`'s last axis addresses x past
/// its first `batch` axes.
Kernel nd(const Value& n, Tensor* x, Tensor* ind, Tensor* up, Tensor* y, bool write) {
  const size_t batch = write ? 0 : size_t(n.getInt("batch", 0));
  const int64_t q = ind->shape.back();
  const Shape sx = strides(x->shape);
  const int64_t slice = product(x->shape, batch + size_t(q), x->shape.size());
  const int64_t rows = int64_t(ind->numel()) / std::max<int64_t>(q, 1), nb = product(x->shape, 0, batch), per = rows / nb;
  const std::string how = write ? n["reduction"].asStr() : std::string();
  const int64_t bstep = product(x->shape, batch, x->shape.size());
  return [=] {
    const float *X = x->ptr(), *I = ind->ptr(), *U = write ? up->ptr() : nullptr;
    float* Y = y->ptr();
    if (write) std::memmove(Y, X, x->numel() * sizeof(float));
    for (int64_t r = 0; r < rows; ++r) {
      int64_t o = (r / per) * bstep;
      for (int64_t k = 0; k < q; ++k) {
        int64_t i = int64_t(I[r * q + k]);
        const int64_t dim = x->shape[batch + size_t(k)];
        if (i < 0) i += dim;
        if (i < 0 || i >= dim) fail("an index out of range");
        o += i * sx[batch + size_t(k)];
      }
      if (!write) std::memcpy(Y + r * slice, X + o, size_t(slice) * sizeof(float));
      else
        for (int64_t k = 0; k < slice; ++k) Y[o + k] = reduced(how, Y[o + k], U[r * slice + k]);
    }
  };
}

Kernel topk(const Value& n, Tensor* x, Tensor* vals, Tensor* ind) {
  const size_t axis = size_t(n["axis"].asInt());
  const bool largest = n.getInt("largest", 1) != 0;
  const int64_t len = x->shape[axis], inner = product(x->shape, axis + 1, x->shape.size()), outer = product(x->shape, 0, axis);
  const int64_t K = (vals ? vals : ind)->shape[axis];
  return [=] {
    const float* X = x->ptr();
    std::vector<int32_t> o(static_cast<size_t>(len));
    for (int64_t a = 0; a < outer; ++a)
      for (int64_t b = 0; b < inner; ++b) {
        auto at = [&](int32_t i) { return X[(a * len + i) * inner + b]; };
        std::iota(o.begin(), o.end(), 0);
        // (equal values: the lower index first)
        std::partial_sort(o.begin(), o.begin() + K, o.end(), [&](int32_t i, int32_t j) {
          return at(i) != at(j) ? (largest ? at(i) > at(j) : at(i) < at(j)) : i < j;
        });
        for (int64_t k = 0; k < K; ++k) {
          if (vals) vals->ptr()[(a * K + k) * inner + b] = at(o[size_t(k)]);
          if (ind) ind->ptr()[(a * K + k) * inner + b] = float(o[size_t(k)]);
        }
      }
  };
}

/// Einsum by its definition: a loop over every index, the products summed.
Kernel einsum(const Value& n, const std::vector<Tensor*>& in, Tensor* y) {
  std::string eq = n["equation"].asStr();
  const size_t arrow = eq.find("->");
  std::string lhs = eq.substr(0, arrow), rhs = arrow == std::string::npos ? "" : eq.substr(arrow + 2);
  std::vector<std::string> terms(1);
  for (char c : lhs)
    if (c == ',') terms.emplace_back();
    else terms.back() += c;
  if (terms.size() != in.size()) fail("Einsum: operands");
  // An ellipsis becomes capital-free names of its own, aligned at the right.
  size_t dots = 0;
  for (size_t k = 0; k < terms.size(); ++k) {
    const size_t e = terms[k].find("...");
    if (e != std::string::npos && terms[k].size() > in[k]->shape.size() + 3) fail("Einsum: a subscript per axis");
    if (e != std::string::npos) dots = std::max(dots, in[k]->shape.size() + 3 - terms[k].size());
  }
  auto expand = [&](std::string t, size_t rank) {
    const size_t e = t.find("...");
    if (e == std::string::npos) return t;
    const size_t m = rank + 3 - t.size();
    std::string d;
    for (size_t k = dots - m; k < dots; ++k) d += char(1 + k);
    return t.substr(0, e) + d + t.substr(e + 3);
  };
  const bool ell = lhs.find("...") != std::string::npos;
  std::map<char, int> seen;
  for (size_t k = 0; k < terms.size(); ++k) {
    terms[k] = expand(terms[k], in[k]->shape.size());
    if (terms[k].size() != in[k]->shape.size()) fail("Einsum: a subscript per axis");
    for (char c : terms[k]) ++seen[c];
  }
  if (arrow == std::string::npos) {  // (implicit: the ellipsis, then the names that appear once, sorted)
    for (auto& s : seen)
      if (s.first < 32 || s.second == 1) rhs += s.first;
  } else if (ell && rhs.find("...") != std::string::npos) {
    std::string d;
    for (size_t k = 0; k < dots; ++k) d += char(1 + k);
    rhs.replace(rhs.find("..."), 3, d);
  }
  std::string names = rhs;
  for (auto& s : seen)
    if (names.find(s.first) == std::string::npos) names += s.first;
  Shape dim(names.size(), 1);
  for (size_t k = 0; k < terms.size(); ++k)
    for (size_t d = 0; d < terms[k].size(); ++d) {
      int64_t& v = dim[names.find(terms[k][d])];
      v = std::max(v, in[k]->shape[d]);
    }
  std::vector<Shape> st(in.size(), Shape(names.size(), 0));
  for (size_t k = 0; k < terms.size(); ++k) {
    const Shape s = strides(in[k]->shape);
    for (size_t d = 0; d < terms[k].size(); ++d)
      if (in[k]->shape[d] != 1) st[k][names.find(terms[k][d])] += s[d];
  }
  const size_t no = rhs.size();
  int64_t made = 1, all_ = 1;  // (the output's elements; every index's, summed ones too)
  for (size_t d = 0; d < dim.size(); ++d) {
    if (dim[d] < 0 || (dim[d] && all_ > (int64_t(1) << 62) / dim[d])) fail("Einsum: a size out of range");
    all_ *= dim[d];
    if (d + 1 == no) made = all_;
  }
  for (size_t k = 0; k < terms.size(); ++k)
    for (size_t d = 0; d < terms[k].size(); ++d)
      if (in[k]->shape[d] != 1 && in[k]->shape[d] != dim[names.find(terms[k][d])]) fail("Einsum: axes of one name differ");
  if (int64_t(y->numel()) != made) fail("Einsum: the output's size");
  const int64_t sums = product(dim, no, dim.size());
  return [=] {
    const Shape all = strides(dim);
    float* Y = y->ptr();
    for (int64_t o = 0, m = int64_t(y->numel()); o < m; ++o) {
      double acc = 0;
      for (int64_t s = 0; s < sums; ++s) {
        int64_t r = o * sums + s;
        std::vector<int64_t> at(in.size(), 0);
        for (size_t d = 0; d < dim.size(); ++d) {
          const int64_t i = r / all[d];
          r %= all[d];
          for (size_t k = 0; k < in.size(); ++k) at[k] += i * st[k][d];
        }
        double p = 1;
        for (size_t k = 0; k < in.size(); ++k) p *= in[k]->ptr()[at[k]];
        acc += p;
      }
      Y[o] = float(acc);
    }
  };
}

/// Pooling over any number of spatial dimensions.
Kernel poolNd(const std::string& op, const Value& n, Tensor* x, Tensor* y) {
  const size_t r = x->shape.size() - 2;
  const Shape k = n["kernel"].ints(), s = n["strides"].ints(), p = n["pads"].ints(), d = n["dilations"].ints();
  const bool incl = n.getInt("count_include_pad", 0) != 0;
  const int kind = op == "MaxPool" ? 0 : op == "AveragePool" ? 1 : 2, lp = int(n.getInt("p", 2));
  const Shape sx = strides(x->shape), sy = strides(y->shape), sk = strides(k);
  return [=] {
    const float* X = x->ptr();
    float* Y = y->ptr();
    const int64_t nc = x->shape[0] * x->shape[1], in1 = product(x->shape, 2, r + 2), out1 = product(y->shape, 2, r + 2), kn = product(k, 0, r);
    for (int64_t c = 0; c < nc; ++c)
      for (int64_t o = 0; o < out1; ++o) {
        double acc = 0;
        float best = -std::numeric_limits<float>::infinity();
        int64_t cnt = 0;
        for (int64_t w = 0; w < kn; ++w) {
          int64_t rest = o, wr = w, at = 0;
          bool inside = true, padded = true;
          for (size_t a = 0; a < r; ++a) {
            const int64_t i = rest / sy[2 + a] * s[a] - p[a] + wr / sk[a] * d[a];
            rest %= sy[2 + a];
            wr %= sk[a];
            inside = inside && i >= 0 && i < x->shape[2 + a];
            padded = padded && i >= -p[a] && i < x->shape[2 + a] + p[r + a];
            at += i * sx[2 + a];
          }
          if (!inside) {
            cnt += incl && kind == 1 && padded;
            continue;
          }
          const float v = X[c * in1 + at];
          ++cnt;
          best = std::max(best, v);
          acc += kind == 2 ? std::pow(std::fabs(double(v)), lp) : double(v);
        }
        Y[c * out1 + o] = kind == 0 ? best : kind == 1 ? float(cnt ? acc / double(cnt) : 0) : float(std::pow(acc, 1.0 / lp));
      }
  };
}

}  // namespace

Kernel buildIndex(const std::string& op, const Value& n, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out) {
  auto I = [&](size_t k) -> Tensor* { return k < in.size() ? in[k] : nullptr; };
  Tensor *x = I(0), *y = out.empty() ? nullptr : out[0];
  if (op == "Acosh") return each(x, y, [](float v) { return std::acosh(v); });
  if (op == "Asinh") return each(x, y, [](float v) { return std::asinh(v); });
  if (op == "Atanh") return each(x, y, [](float v) { return std::atanh(v); });
  if (op == "BitwiseNot") {
    const double lo = n["lo"].asFloat(), hi = n["hi"].asFloat();
    return each(x, y, [lo, hi](float v) { return float(lo < 0 ? -double(v) - 1 : hi - double(v)); });
  }
  if (op == "BitwiseAnd") return bcast(x, I(1), y, [](float a, float b) { return float(int64_t(a) & int64_t(b)); });
  if (op == "BitwiseOr") return bcast(x, I(1), y, [](float a, float b) { return float(int64_t(a) | int64_t(b)); });
  if (op == "BitwiseXor") return bcast(x, I(1), y, [](float a, float b) { return float(int64_t(a) ^ int64_t(b)); });
  if (op == "BitShift") {
    // (8 and 16 bits: a left shift wraps, a right one of a signed value keeps its sign)
    const int64_t bits = n["bits"].asInt(), span = int64_t(1) << bits;
    const bool left = n["left"].asInt() != 0, sgn = n["lo"].asFloat() < 0;
    return bcast(x, I(1), y, [=](float a, float b) {
      // (a shift that is negative or past the type: the sign bit's fill alone)
      const int64_t s = int64_t(b) < 0 || int64_t(b) >= bits ? bits : int64_t(b);
      int64_t v = int64_t(a);
      if (!left) return float(v >> s);
      v = ((v * (int64_t(1) << s)) % span + span) % span;
      return float(sgn && v >= span / 2 ? v - span : v);
    });
  }
  if (op == "ScatterElements") return scatterElements(n, x, I(1), I(2), y);
  if (op == "ScatterND") return nd(n, x, I(1), I(2), y, true);
  if (op == "GatherND") return nd(n, x, I(1), nullptr, y, false);
  if (op == "TopK") return topk(n, x, y, out.size() > 1 ? out[1] : nullptr);
  if (op == "Einsum") return einsum(n, in, y);
  if (op == "PoolNd") return poolNd(n["kind"].asStr(), n, x, y);
  if (op == "OneHot") {  // (the values [off, on] a constant)
    const size_t axis = size_t(n["axis"].asInt());
    const int64_t depth = n["depth"].asInt(), inner = product(y->shape, axis + 1, y->shape.size()), outer = product(y->shape, 0, axis);
    const float off = float(n["off"].asFloat()), on = float(n["on"].asFloat());
    return [=] {
      std::fill(y->ptr(), y->ptr() + y->numel(), off);
      for (int64_t a = 0; a < outer; ++a)
        for (int64_t b = 0; b < inner; ++b) {
          int64_t i = int64_t(x->ptr()[a * inner + b]);
          if (i < 0) i += depth;
          if (i >= 0 && i < depth) y->ptr()[(a * depth + i) * inner + b] = on;
        }
    };
  }
  if (op == "CumProd") {
    const size_t axis = size_t(n["axis"].asInt());
    const bool excl = n.getInt("exclusive", 0) != 0, rev = n.getInt("reverse", 0) != 0;
    const int64_t len = x->shape[axis], inner = product(x->shape, axis + 1, x->shape.size()), outer = product(x->shape, 0, axis);
    return [=] {
      for (int64_t a = 0; a < outer; ++a)
        for (int64_t b = 0; b < inner; ++b) {
          float acc = 1;
          for (int64_t k = 0; k < len; ++k) {
            const int64_t i = (a * len + (rev ? len - 1 - k : k)) * inner + b;
            const float v = x->ptr()[i];
            if (!excl) acc *= v;
            y->ptr()[i] = acc;
            if (excl) acc *= v;
          }
        }
    };
  }
  if (op == "LRN") {
    const int64_t size = n["size"].asInt(), N = x->shape[0], C = x->shape[1], HW = product(x->shape, 2, x->shape.size());
    const float alpha = float(n["alpha"].asFloat()), beta = float(n["beta"].asFloat()), bias = float(n["bias"].asFloat());
    return [=] {
      for (int64_t nn = 0; nn < N; ++nn)
        for (int64_t c = 0; c < C; ++c)
          for (int64_t p = 0; p < HW; ++p) {
            float s = 0;
            for (int64_t j = std::max<int64_t>(0, c - (size - 1) / 2); j <= std::min(C - 1, c + size / 2); ++j) {
              const float v = x->ptr()[(nn * C + j) * HW + p];
              s += v * v;
            }
            const int64_t i = (nn * C + c) * HW + p;
            y->ptr()[i] = x->ptr()[i] / std::pow(bias + alpha / float(size) * s, beta);
          }
    };
  }
  if (op == "ReverseSequence") {
    const size_t ba = size_t(n["batch_axis"].asInt()), ta = size_t(n["time_axis"].asInt());
    const Shape st = strides(x->shape);
    Tensor* len = I(1);
    return [=] {
      for (int64_t k = 0, m = int64_t(x->numel()); k < m; ++k) {
        const int64_t b = k / st[ba] % x->shape[ba], t = k / st[ta] % x->shape[ta], L = int64_t(len->ptr()[b]);
        if (L > x->shape[ta]) fail("ReverseSequence: a length past the time axis");
        y->ptr()[t < L ? k + (L - 1 - 2 * t) * st[ta] : k] = x->ptr()[k];
      }
    };
  }
  if (op == "Det") {
    const int64_t d = x->shape.back(), nb = int64_t(x->numel()) / (d * d);
    return [=] {
      for (int64_t b = 0; b < nb; ++b) {
        std::vector<double> a(x->ptr() + b * d * d, x->ptr() + (b + 1) * d * d);
        double det = 1;
        for (int64_t c = 0; c < d && det != 0; ++c) {
          int64_t p = c;
          for (int64_t r = c + 1; r < d; ++r)
            if (std::fabs(a[size_t(r * d + c)]) > std::fabs(a[size_t(p * d + c)])) p = r;
          if (p != c) {
            for (int64_t k = 0; k < d; ++k) std::swap(a[size_t(c * d + k)], a[size_t(p * d + k)]);
            det = -det;
          }
          const double v = a[size_t(c * d + c)];
          det *= v;
          for (int64_t r = c + 1; r < d && v != 0; ++r) {
            const double f = a[size_t(r * d + c)] / v;
            for (int64_t k = c; k < d; ++k) a[size_t(r * d + k)] -= f * a[size_t(c * d + k)];
          }
        }
        y->ptr()[b] = float(det);
      }
    };
  }
  if (op == "MaxUnpool")
    return [x, ind = I(1), y] {
      std::fill(y->ptr(), y->ptr() + y->numel(), 0.f);
      for (size_t k = 0; k < x->numel(); ++k) {
        const int64_t i = int64_t(ind->ptr()[k]);
        if (i < 0 || i >= int64_t(y->numel())) fail("MaxUnpool: an index out of range");
        y->ptr()[i] = x->ptr()[k];
      }
    };
  return nullptr;
}

}  // namespace rcdl::npu::cpu
