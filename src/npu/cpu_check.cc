// SPDX-License-Identifier: Apache-2.0
//
// What a CPU operator of a model file must fulfil before its kernel is built:
// the shapes, axes, attributes and constants that say how far the kernel reads
// and writes, against the tensors it is given. The kernels themselves check
// nothing (indices computed by the model apart): a file that is damaged, or
// made to do harm, ends here with an error that names the operator.
//
// Element counts and the bounds of every index are what is asked for, not the
// standard's shape rules: a file that never left its buffers goes on loading.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "cpu_ops.h"
#include "rcdl/core/status.h"

namespace rcdl::npu::cpu {

using mpack::Value;

namespace {

constexpr int64_t kMax = kMaxElements;  // of a count, and of an attribute's magnitude: a product of two fits 64 bits

struct Check {
  const std::string& op;
  const Value& n;
  const std::vector<Tensor*>& in;
  const std::vector<Tensor*>& out;

  [[noreturn]] void bad(const std::string& m) const { throw Error(-1, "RCDL npu cpu: " + op + ": " + m); }
  void need(bool ok, const char* m) const {
    if (!ok) bad(m);
  }

  // --- numbers ---
  int64_t mul(int64_t a, int64_t b) const {  // (both >= 0)
    need(a >= 0 && b >= 0 && (a == 0 || b <= kMax / a), "a size out of range");
    return a * b;
  }
  int64_t mul(int64_t a, int64_t b, int64_t c) const { return mul(mul(a, b), c); }
  int64_t mul(int64_t a, int64_t b, int64_t c, int64_t d) const { return mul(mul(a, b, c), d); }
  int64_t product(const Shape& s, size_t a, size_t b) const {
    int64_t p = 1;
    for (size_t k = a; k < b; ++k) p = mul(p, s[k]);
    return p;
  }
  int64_t num(const char* k) const { return ranged(n[k].asInt()); }
  int64_t num(const char* k, int64_t d) const { return ranged(n.getInt(k, d)); }
  int64_t ranged(int64_t v) const {
    need(v >= -kMax && v <= kMax, "an attribute out of range");
    return v;
  }
  /// A list attribute of at least `len` numbers.
  Shape list(const char* k, size_t len) const {
    const Shape v = n[k].ints();
    if (v.size() < len) bad(std::string("attribute ") + k + " has " + std::to_string(v.size()) + " values, not " + std::to_string(len));
    for (int64_t x : v) ranged(x);
    return v;
  }
  int64_t axis(int64_t rank, const char* k = "axis") const {
    const int64_t a = num(k);
    if (a < 0 || a >= rank) bad(std::string("attribute ") + k + " is not an axis of the tensor");
    return a;
  }

  // --- tensors ---
  void usable(const Tensor* t, const char* what) const {
    if (!t) bad(std::string("no ") + what);
    if (!t->raw.empty() || t->raw_ext) bad(std::string(what) + " is an image input as fed");
    if (t->numel() != 0 && !t->ptr()) bad(std::string(what) + " is not a CPU tensor");
  }
  const Tensor& I(size_t k) const {
    const Tensor* t = k < in.size() ? in[k] : nullptr;
    usable(t, "input");
    return *t;
  }
  const Tensor* opt(size_t k) const {
    if (k >= in.size() || !in[k]) return nullptr;
    usable(in[k], "input");
    return in[k];
  }
  const Tensor& Y(size_t k = 0) const {
    const Tensor* t = k < out.size() ? out[k] : nullptr;
    usable(t, "output");
    return *t;
  }
  static int64_t count(const Tensor& t) { return int64_t(t.numel()); }
  void counts(const Tensor& t, int64_t want, const char* what) const {
    if (count(t) != want) bad(std::string(what) + " has " + std::to_string(count(t)) + " elements, not " + std::to_string(want));
  }
  void rank(const Tensor& t, size_t r, const char* what) const {
    if (t.shape.size() != r) bad(std::string(what) + " has " + std::to_string(t.shape.size()) + " axes, not " + std::to_string(r));
  }
  void full(const Tensor& t, const char* what) const {
    if (t.numel() == 0) bad(std::string(what) + " is empty");
  }
  /// `s` spreads over `to` as the standard broadcasts (further axes in front: of length 1).
  bool spreads(const Shape& s, const Shape& to) const {
    for (size_t k = 0; k < s.size(); ++k) {
      const int64_t d = s[s.size() - 1 - k];
      if (d != 1 && (k >= to.size() || d != to[to.size() - 1 - k])) return false;
    }
    return true;
  }
  void bcast(const Tensor& t, const Shape& to) const { need(spreads(t.shape, to), "an input that does not broadcast to the output"); }

  // --- operators ---
  void same() const { counts(Y(), count(I(0)), "the output"); }
  /// Every input the output's count (then element by element), or each broadcast to its shape.
  void broadcast(size_t inputs) const {
    bool all = true;
    for (size_t k = 0; k < inputs; ++k) all = all && count(I(k)) == count(Y());
    if (all && inputs == 2) return;
    for (size_t k = 0; k < inputs; ++k) bcast(I(k), Y().shape);
  }
  void reduce() const {
    const Shape& s = I(0).shape;
    std::vector<char> red(s.size(), 0);
    for (int64_t a : n["axes"].ints()) {
      need(a >= 0 && a < int64_t(s.size()), "attribute axes: not an axis of the input");
      red[size_t(a)] = 1;
    }
    int64_t kept = 1;
    for (size_t d = 0; d < s.size(); ++d)
      if (!red[d]) kept = mul(kept, s[d]);
    counts(Y(), kept, "the output");
  }
  void softmax() const {
    const Tensor& x = I(0);
    const int64_t a = num("axis"), r = int64_t(x.shape.size());
    need(a >= 0 && a <= r && (a < r || r == 0 || num("flatten", 0) != 0), "attribute axis is not an axis of the tensor");
    full(x, "the input");
    same();
  }
  /// The input's elements in front of an axis, along it and behind it.
  struct Around {
    int64_t outer, len, inner;
  };
  Around around(const Shape& s, int64_t a) const { return {product(s, 0, size_t(a)), s[size_t(a)], product(s, size_t(a) + 1, s.size())}; }
  void arg() const {
    const Shape& s = I(0).shape;
    const Around r = around(s, axis(int64_t(s.size())));
    full(I(0), "the input");
    counts(Y(), mul(r.outer, r.inner), "the output");
  }
  void layerNorm() const {
    const Shape& s = I(0).shape;
    const int64_t a = num("axis");
    need(a >= 0 && a <= int64_t(s.size()), "attribute axis is not an axis of the tensor");
    const int64_t inner = product(s, size_t(a), s.size());
    for (size_t k : {size_t(1), size_t(2)})
      if (const Tensor* t = opt(k); t && count(*t) != 1) counts(*t, inner, k == 1 ? "the scale" : "the bias");
    same();
  }
  void instanceNorm() const {
    const Shape& s = I(0).shape;
    need(s.size() >= 2, "an input of fewer than 2 axes");
    full(I(0), "the input");
    counts(I(1), s[1], "the scale");
    counts(I(2), s[1], "the bias");
    same();
  }
  void groupNormCoef() const {  // (its builder checks the counts)
    full(I(0), "the input");
    for (size_t k = 1; k < 5; ++k)
      if (const Tensor* t = opt(k)) full(*t, "an input");
    const int64_t c = I(0).shape.size() > 1 ? I(0).shape[1] : 1;
    counts(Y(), mul(2, c), "the output");
  }
  void batchNorm() const {
    const Shape& s = I(0).shape;
    need(!s.empty(), "an input without axes");
    const int64_t c = s.size() > 1 ? s[1] : 1;
    for (size_t k = 1; k < 5; ++k) counts(I(k), c, "a value per channel");
    same();
  }
  void lpNorm() const {
    axis(int64_t(I(0).shape.size()));
    same();
  }
  void matMul() const {
    Shape a = I(0).shape, b = I(1).shape;
    need(!a.empty() && !b.empty(), "an operand without axes");
    if (a.size() == 1) a.insert(a.begin(), 1);
    if (b.size() == 1) b.push_back(1);
    need(a.back() == b[b.size() - 2], "inner dimensions differ");
    int64_t batches = 1;
    const size_t ra = a.size() - 2, rb = b.size() - 2, r = std::max(ra, rb);
    for (size_t k = 0; k < r; ++k) {
      const int64_t da = k + ra >= r ? a[k + ra - r] : 1, db = k + rb >= r ? b[k + rb - r] : 1;
      need(da == db || da == 1 || db == 1, "batches that do not broadcast");
      batches = mul(batches, da == 1 ? db : da);
    }
    counts(Y(), mul(batches, a[a.size() - 2], b.back()), "the output");
  }
  void gemm() const {
    const Tensor &a = I(0), &b = I(1);
    rank(a, 2, "A");
    rank(b, 2, "B");
    const size_t ta = n["transA"].asInt() != 0, tb = n["transB"].asInt() != 0;
    need(a.shape[1 - ta] == b.shape[tb], "inner dimensions differ");
    const Shape y{a.shape[ta], b.shape[1 - tb]};
    if (const Tensor* c = opt(2)) bcast(*c, y);
    counts(Y(), mul(y[0], y[1]), "the output");
  }
  struct Win {
    int64_t kh, kw;
    bool plain;  // 1 x 1, stride 1, no padding
  };
  Win window() const {
    const Shape k = list("kernel", 2), s = list("strides", 2), p = list("pads", 4), d = list("dilations", 2);
    need(k[0] >= 1 && k[1] >= 1 && s[0] >= 1 && s[1] >= 1 && d[0] >= 1 && d[1] >= 1, "kernel, strides and dilations are 1 or more");
    return {k[0], k[1], k[0] == 1 && k[1] == 1 && s[0] == 1 && s[1] == 1 && !p[0] && !p[1] && !p[2] && !p[3]};
  }
  struct Map {
    int64_t N, C, H, W;
  };
  Map map(const Tensor& t, const char* what) const {
    const Shape& s = t.shape;
    if (s.size() != 3 && s.size() != 4) bad(std::string(what) + " has " + std::to_string(s.size()) + " axes, not 3 or 4");
    return {s[0], s[1], s.size() == 4 ? s[2] : 1, s.back()};
  }
  void conv(bool transposed) const {
    const Win k = window();
    const Map x = map(I(0), "the input"), y = map(Y(), "the output");
    const int64_t g = num("group");
    full(I(0), "the input");
    full(Y(), "the output");
    need(g >= 1 && x.C % g == 0 && y.C % g == 0, "groups that do not divide the channels");
    need(x.N == y.N, "input and output of different batches");
    counts(I(1), transposed ? mul(x.C, y.C / g, k.kh, k.kw) : mul(y.C, x.C / g, k.kh, k.kw), "the kernel");
    if (const Tensor* b = opt(2)) counts(*b, y.C, "the bias");
    // (a plain 1 x 1 reads the input where it lies, as many positions as the output has)
    if (!transposed && k.plain) need(x.H == y.H && x.W == y.W, "a 1x1 convolution whose output has another size");
  }
  void pool() const {
    const Win k = window();
    const Map x = map(I(0), "the input"), y = map(Y(), "the output");
    mul(k.kh, k.kw);
    full(I(0), "the input");
    need(x.N == y.N && x.C == y.C, "input and output of different channels");
  }
  void globalPool() const {
    const Shape& s = I(0).shape;
    need(s.size() >= 2, "an input of fewer than 2 axes");
    counts(Y(), mul(s[0], s[1]), "the output");
  }
  /// What compilers up to 0.13.0 wrote for a position grid shared by two pictures (NeuFlow): a Concat of one
  /// picture's rows with a part that has both. Each part gives its leading rows, buildConcat() does the same.
  bool leading(const Tensor& whole, const std::vector<Tensor*>& p) const {
    if (op != "Concat") return false;
    const size_t a = size_t(axis(int64_t(whole.shape.size())));
    const int64_t outer = product(whole.shape, 0, a);
    int64_t sum = 0;
    for (const Tensor* t : p) {
      if (t->shape.size() != whole.shape.size()) return false;
      const int64_t b = product(t->shape, a, t->shape.size());
      if (count(*t) < outer * b) return false;
      sum += b;
    }
    return outer * sum == count(whole);
  }
  /// The parts of a Concat or Split along `whole`'s axis: together its elements, each a whole number per outer row.
  void parts(const Tensor& whole, const std::vector<Tensor*>& p, const char* what) const {
    const int64_t outer = product(whole.shape, 0, size_t(axis(int64_t(whole.shape.size()))));
    int64_t sum = 0;
    need(!p.empty(), "no parts");
    for (const Tensor* t : p) {
      usable(t, what);
      need(outer == 0 ? count(*t) == 0 : count(*t) % outer == 0, "a part that does not fit the axes in front");
      sum += count(*t);
      need(sum <= kMax, "a size out of range");
    }
    if (sum != count(whole) && !leading(whole, p)) bad("the parts hold " + std::to_string(sum) + " elements, the whole " + std::to_string(count(whole)));
  }
  void slice() const {
    const Shape &x = I(0).shape, &y = Y().shape;
    const size_t r = x.size();
    rank(Y(), r, "the output");
    const Shape at = n["starts"].ints(), st = n["steps"].ints();
    need(at.size() >= r && st.size() >= r, "a start and a step per axis");
    for (size_t d = 0; d < r && count(Y()); ++d) {
      need(at[d] >= 0 && at[d] < x[d], "a start outside the input");
      if (y[d] > 1) need(st[d] >= -kMax && st[d] <= kMax && at[d] + (y[d] - 1) * st[d] >= 0 && at[d] + (y[d] - 1) * st[d] < x[d], "an end outside the input");
    }
  }
  void transpose() const {
    const Shape &x = I(0).shape, &y = Y().shape, p = n["perm"].ints();
    rank(Y(), x.size(), "the output");
    need(p.size() == x.size(), "attribute perm: one entry per axis");
    std::vector<char> seen(p.size(), 0);
    for (size_t d = 0; d < p.size(); ++d) {
      need(p[d] >= 0 && p[d] < int64_t(p.size()) && !seen[size_t(p[d])], "attribute perm is no permutation");
      seen[size_t(p[d])] = 1;
      need(y[d] == x[size_t(p[d])], "an output of another shape");
    }
  }
  void tile() const {
    const Shape &x = I(0).shape, &y = Y().shape;
    rank(Y(), x.size(), "the output");
    if (count(Y()) == 0) return;
    full(I(0), "the input");
    for (size_t d = 0; d < x.size(); ++d) need(y[d] % x[d] == 0, "an output that is no multiple of the input");
  }
  void gather() const {
    const Shape& s = I(0).shape;
    const Around r = around(s, axis(int64_t(s.size())));
    counts(Y(), mul(r.outer, count(I(1)), r.inner), "the output");
  }
  void gatherElements() const {
    const Shape &x = I(0).shape, &y = Y().shape;
    const int64_t a = axis(int64_t(x.size()));
    rank(Y(), x.size(), "the output");
    counts(I(1), count(Y()), "the indices");
    for (size_t d = 0; d < x.size(); ++d) need(int64_t(d) == a || y[d] <= x[d], "indices past an axis of the input");
  }
  void pad() const {
    const Shape &x = I(0).shape;
    rank(Y(), x.size(), "the output");
    list("pads", 2 * x.size());
    if (n["mode"].asStr() != "constant" && count(Y())) full(I(0), "the input");
  }
  void resize() const {
    const Shape &x = I(0).shape, &y = Y().shape;
    const size_t r = x.size();
    need(r >= 1, "an input without axes");
    rank(Y(), r, "the output");
    const std::vector<float> s = n["scales"].floats();
    need(s.size() >= r, "attribute scales: one per axis");
    for (size_t d = 0; d < r; ++d) {
      need(d + 2 >= r || x[d] == y[d], "only the last two axes may change size");
      need(d + 2 < r || (s[d] > 0 && std::isfinite(s[d])), "a scale that is not a positive number");
    }
    full(I(0), "the input");
    mul(product(x, 0, r - 1), y[r - 1]);  // (the pass along the rows)
  }
  void quant() const {
    const Tensor &x = I(0), &s = I(1);
    const Tensor* z = opt(2);
    same();
    full(s, "the scale");
    if (z) counts(*z, count(s), "the zero point");
    if (count(s) == 1) return;
    const int64_t a = num("axis", 1), block = num("block", 0);
    need(a >= 0 && a < int64_t(x.shape.size()), "attribute axis is not an axis of the tensor");
    const Around r = around(x.shape, a);
    if (!block) return counts(s, r.len, "the scale");
    need(block > 0 && s.shape.size() > size_t(a), "a scale per block of the axis");
    need(mul(s.shape[size_t(a)], block) >= r.len, "fewer scales than blocks of the axis");
    counts(s, mul(r.outer, s.shape[size_t(a)], r.inner), "the scale");
  }
  void depthSpace() const {
    const Shape& s = I(0).shape;
    rank(I(0), 4, "the input");
    const int64_t b = num("blocksize");
    need(b >= 1, "attribute blocksize is 1 or more");
    if (op == "DepthToSpace") need(s[1] % mul(b, b) == 0, "blocks that do not divide the channels");
    else need(s[2] % b == 0 && s[3] % b == 0, "blocks that do not divide the image");
    same();
  }
  void gridSample() const {
    const Shape &x = I(0).shape, &y = Y().shape;
    rank(I(0), 4, "the input");
    rank(Y(), 4, "the output");
    need(x[0] == y[0] && x[1] == y[1], "input and output of different channels");
    counts(I(1), mul(y[0], y[2], y[3], 2), "the grid");
  }
  void rnn() const {
    const Shape& x = I(0).shape;
    rank(I(0), 3, "the input");
    full(I(0), "the input");
    const int64_t h = num("hidden"), dirs = n["direction"].asStr() == "bidirectional" ? 2 : 1;
    need(h >= 1, "attribute hidden is 1 or more");
    const int64_t gh = mul(op == "LSTM" ? 4 : op == "GRU" ? 3 : 1, h), state = mul(dirs, x[1], h);
    counts(I(1), mul(dirs, gh, x[2]), "W");
    counts(I(2), mul(dirs, gh, h), "R");
    if (const Tensor* t = opt(3)) counts(*t, mul(2, dirs, gh), "B");
    if (const Tensor* t = opt(4)) counts(*t, x[1], "sequence_lens");
    for (size_t k : {size_t(5), size_t(6)})
      if (const Tensor* t = opt(k)) counts(*t, state, "an initial state");
    if (const Tensor* t = opt(7)) counts(*t, mul(3, dirs, h), "P");
    mul(mul(dirs, x[0], x[1]), gh);
    for (size_t k = 0; k < out.size() && k < 3; ++k)
      if (out[k]) counts(Y(k), k ? state : mul(x[0], state), "an output");
  }
  void preprocess() const {
    const Tensor* x = in.empty() ? nullptr : in[0];
    need(x && x->rawData(), "its input is no image as fed");
    rank(*x, 4, "the input");
    const size_t c = size_t(x->shape[3]);
    full(*x, "the input");
    need(x->raw_ext || x->raw.size() == x->numel() * (x->raw_f32 ? 4 : 1), "the input's bytes");
    need(n["mean"].size() >= c && n["std"].size() >= c, "a mean and a std per channel");
    counts(Y(), count(*x), "the output");
  }
  void scatterElements() const {
    const Shape &x = I(0).shape, &i = I(1).shape;
    const int64_t a = axis(int64_t(x.size()));
    rank(I(1), x.size(), "the indices");
    counts(I(2), count(I(1)), "the updates");
    for (size_t d = 0; d < x.size(); ++d) need(int64_t(d) == a || i[d] <= x[d], "indices past an axis of the input");
    same();
  }
  void nd(bool write) const {
    const Shape &x = I(0).shape, &i = I(1).shape;
    need(!i.empty(), "indices without axes");
    const int64_t batch = write ? 0 : num("batch", 0), q = i.back();
    need(batch >= 0 && batch < int64_t(i.size()) && q >= 1 && batch + q <= int64_t(x.size()), "indices of more axes than the input has");
    const int64_t rows = product(i, 0, i.size() - 1), nb = product(x, 0, size_t(batch));
    const int64_t values = mul(rows, product(x, size_t(batch + q), x.size()));
    full(I(0), "the input");
    need(rows % nb == 0, "batches of indices and of the input differ");
    if (write) {
      counts(I(2), values, "the updates");
      same();
    } else {
      counts(Y(), values, "the output");
    }
  }
  void topk() const {
    const Shape& x = I(0).shape;
    const Around r = around(x, axis(int64_t(x.size())));
    int64_t k = -1;
    for (size_t o = 0; o < out.size() && o < 2; ++o) {
      if (!out[o]) continue;
      rank(Y(o), x.size(), "an output");
      const int64_t v = Y(o).shape[size_t(num("axis"))];
      need(k < 0 || v == k, "values and indices of different K");
      k = v;
      need(k <= r.len, "K past the end of the axis");
      counts(Y(o), mul(r.outer, k, r.inner), "an output");
    }
    need(k >= 0, "no output");
  }
  void oneHot() const {
    const Shape& y = Y().shape;
    const Around r = around(y, axis(int64_t(y.size())));
    need(r.len == num("depth"), "attribute depth is not the output's axis");
    counts(I(0), mul(r.outer, r.inner), "the indices");
  }
  void poolNd() const {
    const Shape &x = I(0).shape, &y = Y().shape;
    need(x.size() >= 3 && y.size() == x.size(), "input and output of 3 axes or more");
    const size_t r = x.size() - 2;
    const Shape k = list("kernel", r), s = list("strides", r), d = list("dilations", r);
    list("pads", 2 * r);
    for (size_t a = 0; a < r; ++a) need(k[a] >= 1 && s[a] >= 1 && d[a] >= 1, "kernel, strides and dilations are 1 or more");
    need(k.size() == r, "attribute kernel: one side per axis");
    product(k, 0, r);
    full(I(0), "the input");
    need(x[0] == y[0] && x[1] == y[1], "input and output of different channels");
  }

  void run() const {
    if (op == "Preprocess") return preprocess();
    for (const Tensor* o : out)  // (a kernel that writes what it reads: only as the loader itself puts them)
      for (const Tensor* i : in) need(!o || o != i, "an input that is its output too");
    static const std::vector<std::string> kUnary = {
        "Relu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Abs", "Neg", "Erf", "Sin", "Cos", "Tan", "Atan", "Asin", "Acos",
        "Sinh", "Cosh", "Floor", "Ceil", "Round", "Reciprocal", "Sign", "Not", "IsNaN", "IsInf", "Softplus", "Softsign",
        "Mish", "HardSwish", "Identity", "Reshape", "LeakyRelu", "Elu", "Celu", "ThresholdedRelu", "Selu", "HardSigmoid",
        "Gelu", "Clip", "Cast", "Acosh", "Asinh", "Atanh", "BitwiseNot"};
    static const std::vector<std::string> kBinary = {
        "Add", "Sum", "Sub", "Mul", "Div", "Mean", "Pow", "Max", "Min", "Equal", "Greater", "Less", "GreaterOrEqual",
        "LessOrEqual", "And", "Or", "Xor", "PRelu", "Mod"};
    const auto among = [&](const std::vector<std::string>& v) { return std::find(v.begin(), v.end(), op) != v.end(); };
    if (among(kUnary)) return same();
    if (among(kBinary)) {
      need(in.size() == 2, "two operands");
      return broadcast(2);
    }
    if (op == "BitwiseAnd" || op == "BitwiseOr" || op == "BitwiseXor" || op == "BitShift") {
      if (op == "BitShift") need(num("bits") >= 1 && num("bits") <= 32, "attribute bits is 1 to 32");
      for (size_t k : {size_t(0), size_t(1)}) {
        bcast(I(k), Y().shape);
        need(I(k).shape.size() <= Y().shape.size(), "an operand of more axes than the output");
      }
      return;
    }
    if (op == "Where") return broadcast(3);
    if (op.rfind("Reduce", 0) == 0) return reduce();
    if (op == "ArgMax" || op == "ArgMin") return arg();
    if (op == "Softmax" || op == "LogSoftmax" || op == "Hardmax") return softmax();
    if (op == "LayerNormalization") return layerNorm();
    if (op == "InstanceNormalization") return instanceNorm();
    if (op == "GroupNormCoef") return groupNormCoef();
    if (op == "BatchNormalization") return batchNorm();
    if (op == "LpNormalization") return lpNorm();
    if (op == "MatMul") return matMul();
    if (op == "Gemm") return gemm();
    if (op == "Conv" || op == "ConvTranspose") return conv(op != "Conv");
    if (op == "MaxPool" || op == "AveragePool" || op == "LpPool") return pool();
    if (op == "GlobalAveragePool" || op == "GlobalMaxPool") return globalPool();
    if (op == "Concat") return parts(Y(), in, "input");
    if (op == "Split") return parts(I(0), out, "output");
    if (op == "Slice") return slice();
    if (op == "Transpose") return transpose();
    if (op == "Expand") return bcast(I(0), Y().shape);
    if (op == "Tile") return tile();
    if (op == "Gather") return gather();
    if (op == "GatherElements") return gatherElements();
    if (op == "Pad") return pad();
    if (op == "Resize") return resize();
    if (op == "QuantizeLinear" || op == "DequantizeLinear") return quant();
    if (op == "DepthToSpace" || op == "SpaceToDepth") return depthSpace();
    if (op == "CumSum" || op == "CumProd") return lpNorm();
    if (op == "Trilu") {
      need(I(0).shape.size() >= 2, "an input of fewer than 2 axes");
      num("k");
      return same();
    }
    if (op == "GridSample") return gridSample();
    if (op == "LSTM" || op == "GRU" || op == "RNN") return rnn();
    if (op == "ScatterElements") return scatterElements();
    if (op == "ScatterND" || op == "GatherND") return nd(op == "ScatterND");
    if (op == "TopK") return topk();
    if (op == "Einsum") {  // (its builder, which reads the equation, checks the axes)
      for (size_t k = 0; k < in.size(); ++k) I(k);
      Y();
      return;
    }
    if (op == "PoolNd") return poolNd();
    if (op == "OneHot") return oneHot();
    if (op == "LRN") {
      need(I(0).shape.size() >= 2, "an input of fewer than 2 axes");
      need(num("size") >= 1, "attribute size is 1 or more");
      return same();
    }
    if (op == "ReverseSequence") {  // (the lengths are the model's: checked as it runs)
      const Shape& s = I(0).shape;
      const int64_t b = axis(int64_t(s.size()), "batch_axis"), t = axis(int64_t(s.size()), "time_axis");
      need(b != t, "one axis for batch and time");
      counts(I(1), s[size_t(b)], "the lengths");
      return same();
    }
    if (op == "Det") {
      const Shape& s = I(0).shape;
      need(s.size() >= 2 && s.back() == s[s.size() - 2] && s.back() >= 1, "matrices that are not square");
      return counts(Y(), product(s, 0, s.size() - 2), "the output");
    }
    if (op == "MaxUnpool") {
      Y();
      return counts(I(1), count(I(0)), "the indices");
    }
    throw Error(-1, "RCDL npu cpu: operator " + op + " is not supported");  // (an operator without a check here is none that may run)
  }
};

}  // namespace

void check(const Value& node, const std::vector<Tensor*>& in, const std::vector<Tensor*>& out) {
  const std::string op = node["op"].asStr();
  Check{op, node, in, out}.run();
}

}  // namespace rcdl::npu::cpu
