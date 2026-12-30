// Faulty model files (src/npu/cpu_check.cc, mpack.h): an operator whose shapes, axes, attributes or
// constants do not fit its tensors is refused when it is built, with an error that names it, and
// indices the model computes are checked as it runs. Each case is a sound node, which must build and
// run, then the same node with one thing wrong.
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "cpu_ops.h"
#include "mpack.h"
#include "pool_node.h"

namespace cpu = rcdl::npu::cpu;
using rcdl::npu::mpack::Parser;
using rcdl::npu::mpack::Value;
using L = std::vector<int64_t>;

static Value I(int64_t i) { Value v; v.kind = Value::kInt; v.i = i; return v; }
static Value F(double f) { Value v; v.kind = Value::kFloat; v.f = f; return v; }
static Value S(const std::string& s) { Value v; v.kind = Value::kStr; v.s = s; return v; }
static Value N(const L& l) { Value v; v.kind = Value::kList; for (int64_t i : l) v.list.push_back(I(i)); return v; }

struct Node {
  std::string op;
  std::map<std::string, Value> at;
  std::vector<L> in, out;
  std::vector<float> index;  // the second input's values, when given
};
using Change = std::function<void(Node&)>;

static std::string attempt(const Node& n) {
  Value v;
  v.kind = Value::kMap;
  v.map = n.at;
  v.map["op"] = S(n.op);
  std::vector<cpu::Tensor> ts(n.in.size() + n.out.size());
  std::vector<cpu::Tensor*> in, out;
  for (size_t k = 0; k < ts.size(); ++k) {
    ts[k].shape = k < n.in.size() ? n.in[k] : n.out[k - n.in.size()];
    ts[k].data.assign(ts[k].numel(), 1.f);
    (k < n.in.size() ? in : out).push_back(&ts[k]);
  }
  for (size_t k = 0; k < n.index.size() && k < ts.at(1).data.size(); ++k) ts[1].data[k] = n.index[k];
  try {
    cpu::build(v, in, out)();
  } catch (const rcdl::Error& e) {
    return e.what();
  }
  return "";
}

static int bad = 0, cases = 0;
static void test(const Node& n, const std::vector<Change>& faults) {
  ++cases;
  const std::string e = attempt(n);
  if (!e.empty()) ++bad, std::printf("%s: a sound node is refused: %s\n", n.op.c_str(), e.c_str());
  for (size_t k = 0; k < faults.size(); ++k) {
    ++cases;
    Node f = n;
    faults[k](f);
    const std::string m = attempt(f);
    if (m.find(f.op) == std::string::npos) ++bad, std::printf("%s, fault %zu: %s\n", n.op.c_str(), k, m.empty() ? "not refused" : m.c_str());
  }
}

int main() {
  const Change small_out = [](Node& n) { n.out[0].back() -= 1; }, big_out = [](Node& n) { n.out[0][0] += 1; };
  const auto set = [](const char* k, Value v) -> Change { return [=](Node& n) { n.at[k] = v; }; };
  const auto shape = [](size_t k, L s) -> Change { return [=](Node& n) { n.in[k] = s; }; };

  test({"Relu", {}, {{2, 3}}, {{2, 3}}, {}}, {small_out, big_out});
  test({"Add", {}, {{2, 3}, {3}}, {{2, 3}}, {}}, {shape(1, {2}), shape(1, {4, 2, 3}), small_out});
  test({"Where", {}, {{3}, {2, 3}, {1}}, {{2, 3}}, {}}, {shape(0, {2}), small_out});
  test({"BitShift", {{"bits", I(8)}, {"left", I(1)}, {"lo", F(0)}}, {{4}, {1}}, {{4}}, {}}, {shape(1, {3}), set("bits", I(70))});
  test({"ReduceSum", {{"axes", N({1})}}, {{2, 3}}, {{2, 1}}, {}}, {set("axes", N({2})), set("axes", N({-1})), big_out});
  test({"Softmax", {{"axis", I(1)}}, {{2, 3}}, {{2, 3}}, {}}, {set("axis", I(2)), set("axis", I(-1)), small_out});
  test({"ArgMax", {{"axis", I(0)}}, {{2, 3}}, {{1, 3}}, {}}, {set("axis", I(5)), small_out});
  test({"LayerNormalization", {{"axis", I(1)}, {"epsilon", F(1e-5)}}, {{2, 3}, {3}, {3}}, {{2, 3}}, {}},
       {shape(1, {2}), shape(2, {2}), set("axis", I(3))});
  test({"InstanceNormalization", {{"epsilon", F(1e-5)}}, {{1, 4, 5}, {4}, {4}}, {{1, 4, 5}}, {}}, {shape(1, {3}), shape(2, {3})});
  test({"BatchNormalization", {{"epsilon", F(1e-5)}}, {{1, 4, 5}, {4}, {4}, {4}, {4}}, {{1, 4, 5}}, {}},
       {shape(3, {3}), shape(4, {2}), [](Node& n) { n.in.pop_back(); }});
  test({"MatMul", {}, {{2, 3, 4}, {4, 5}}, {{2, 3, 5}}, {}}, {shape(1, {3, 5}), shape(1, {3, 4, 5}), small_out, shape(0, {})});
  test({"Gemm", {{"transA", I(0)}, {"transB", I(1)}, {"alpha", F(1)}, {"beta", F(1)}}, {{2, 4}, {5, 4}, {5}}, {{2, 5}}, {}},
       {shape(1, {4, 5}), shape(2, {2}), small_out, shape(0, {8})});
  const std::map<std::string, Value> win = {{"kernel", N({3, 3})}, {"strides", N({1, 1})}, {"pads", N({1, 1, 1, 1})}, {"dilations", N({1, 1})}, {"group", I(1)}};
  test({"Conv", win, {{1, 2, 6, 6}, {4, 2, 3, 3}, {4}}, {{1, 4, 6, 6}}, {}},
       {shape(1, {4, 2, 3, 2}), shape(2, {3}), set("group", I(0)), set("group", I(3)), set("pads", N({1, 1})), set("kernel", N({5, 5})), shape(0, {1, 3, 6, 6}), big_out});
  std::map<std::string, Value> one = win;
  one["kernel"] = N({1, 1}), one["pads"] = N({0, 0, 0, 0});
  test({"Conv", one, {{1, 2, 6, 6}, {4, 2, 1, 1}}, {{1, 4, 6, 6}}, {}}, {[](Node& n) { n.out[0] = {1, 4, 8, 6}; }});
  test({"ConvTranspose", win, {{1, 2, 6, 6}, {2, 4, 3, 3}}, {{1, 4, 6, 6}}, {}}, {shape(1, {2, 3, 3, 3}), big_out});
  test({"MaxPool", win, {{1, 2, 6, 6}}, {{1, 2, 6, 6}}, {}}, {set("dilations", N({-1, 1})), set("strides", N({0, 1})), [](Node& n) { n.out[0][1] = 3; }});
  test({"PoolNd", {{"kind", S("MaxPool")}, {"kernel", N({2})}, {"strides", N({2})}, {"pads", N({0, 0})}, {"dilations", N({1})}}, {{1, 2, 6}}, {{1, 2, 3}}, {}},
       {set("pads", N({0})), set("strides", N({})), big_out});
  test({"GlobalAveragePool", {}, {{1, 2, 6}}, {{1, 2, 1}}, {}}, {[](Node& n) { n.out[0] = {1, 1, 1}; }});
  // (the fault that began this: more in the parts than the output holds)
  test({"Concat", {{"axis", I(1)}}, {{2, 3}, {2, 4}}, {{2, 7}}, {}}, {small_out, shape(1, {2, 5}), set("axis", I(2)), set("axis", I(-1))});
  // Files of the compilers up to 0.13.0 (NeuFlow): the grid of positions still has both pictures' rows. It
  // gives the first picture's, and nothing is written behind the output.
  test({"Concat", {{"axis", I(1)}}, {{1, 3, 2}, {2, 2, 2}}, {{1, 5, 2}}, {}}, {small_out, shape(1, {2, 3, 2}), shape(1, {8})});
  {
    ++cases;
    Value v;
    v.kind = Value::kMap;
    v.map = {{"op", S("Concat")}, {"axis", I(1)}};
    cpu::Tensor a, b, y;
    a.shape = {1, 1, 2}, a.data = {1, 2};
    b.shape = {2, 1, 2}, b.data = {3, 4, 5, 6};
    y.shape = {1, 2, 2}, y.data = {0, 0, 0, 0, 7, 7};
    cpu::build(v, {&a, &b}, {&y})();
    if (std::vector<float>(y.data.begin(), y.data.end()) != std::vector<float>{1, 2, 3, 4, 7, 7}) ++bad, std::printf("Concat of leading rows: wrong values\n");
  }
  test({"Split", {{"axis", I(1)}}, {{2, 7}}, {{2, 3}, {2, 4}}, {}}, {small_out, [](Node& n) { n.out[1] = {2, 9}; }, set("axis", I(4))});
  test({"Slice", {{"starts", N({0, 4})}, {"steps", N({1, -2})}}, {{2, 5}}, {{2, 3}}, {}},
       {set("starts", N({0, 5})), set("starts", N({0, 3})), set("steps", N({1, 2})), set("starts", N({0})), set("starts", N({-1, 4}))});
  test({"Transpose", {{"perm", N({1, 0})}}, {{2, 5}}, {{5, 2}}, {}}, {set("perm", N({1, 1})), set("perm", N({1, 2})), set("perm", N({0, 1})), set("perm", N({1}))});
  test({"Expand", {}, {{1, 5}}, {{4, 5}}, {}}, {shape(0, {3, 5}), small_out});
  test({"Tile", {}, {{2, 5}}, {{4, 5}}, {}}, {shape(0, {0, 5}), shape(0, {10}), small_out});
  test({"Gather", {{"axis", I(0)}}, {{3, 4}, {2}}, {{2, 4}}, {0, 2}}, {small_out, set("axis", I(2)), [](Node& n) { n.index = {0, 3}; }});
  test({"GatherElements", {{"axis", I(1)}}, {{2, 4}, {2, 2}}, {{2, 2}}, {0, 3, -1, 1}},
       {[](Node& n) { n.index = {0, 4, 0, 0}; }, [](Node& n) { n.index = {-5, 0, 0, 0}; }, shape(1, {2, 1}), set("axis", I(2)), shape(0, {1, 4})});
  test({"ReverseSequence", {{"batch_axis", I(0)}, {"time_axis", I(1)}}, {{2, 4}, {2}}, {{2, 4}}, {4, 2}},
       {[](Node& n) { n.index = {5, 2}; }, shape(1, {1}), set("time_axis", I(0)), set("batch_axis", I(7))});
  test({"ScatterElements", {{"axis", I(1)}, {"reduction", S("none")}}, {{2, 4}, {2, 1}, {2, 1}}, {{2, 4}}, {0, 3}},
       {[](Node& n) { n.index = {0, 4}; }, shape(2, {1, 1}), small_out, [](Node& n) { n.in[1] = n.in[2] = {3, 1}; }});
  test({"ScatterND", {{"reduction", S("none")}}, {{3, 4}, {2, 1}, {2, 4}}, {{3, 4}}, {0, 2}}, {shape(2, {1, 4}), shape(1, {2, 3}), small_out});
  test({"GatherND", {{"batch", I(0)}}, {{3, 4}, {2, 1}}, {{2, 4}}, {0, 2}}, {small_out, set("batch", I(2)), shape(1, {2, 3})});
  test({"TopK", {{"axis", I(1)}}, {{2, 5}}, {{2, 3}, {2, 3}}, {}}, {[](Node& n) { n.out[0] = n.out[1] = {2, 6}; }, small_out, set("axis", I(2))});
  test({"Pad", {{"pads", N({0, 1, 0, 1})}, {"mode", S("edge")}, {"value", F(0)}}, {{2, 3}}, {{2, 5}}, {}}, {set("pads", N({0, 1})), shape(0, {2, 0}), shape(0, {6})});
  test({"Resize", {{"scales", N({1, 1, 2, 2})}, {"mode", S("linear")}, {"ctm", S("half_pixel")}, {"nearest", S("floor")}, {"cubic_a", F(-0.75)}, {"exclude_outside", I(0)}},
        {{1, 2, 3, 3}}, {{1, 2, 6, 6}}, {}},
       {set("scales", N({1, 1})), set("scales", N({1, 1, 0, 2})), shape(0, {1, 2, 0, 3}), big_out});
  test({"QuantizeLinear", {{"axis", I(1)}}, {{2, 3}, {3}, {3}}, {{2, 3}}, {}}, {shape(1, {2}), shape(2, {2}), set("axis", I(2)), set("block", I(-1))});
  test({"DepthToSpace", {{"blocksize", I(2)}}, {{1, 8, 3, 3}}, {{1, 2, 6, 6}}, {}}, {set("blocksize", I(0)), set("blocksize", I(3)), small_out});
  test({"SpaceToDepth", {{"blocksize", I(2)}}, {{1, 2, 6, 6}}, {{1, 8, 3, 3}}, {}}, {set("blocksize", I(4)), shape(0, {1, 2, 36})});
  test({"CumSum", {{"axis", I(1)}, {"exclusive", I(0)}, {"reverse", I(0)}}, {{2, 3}}, {{2, 3}}, {}}, {set("axis", I(2)), small_out});
  test({"Trilu", {{"upper", I(1)}, {"k", I(0)}}, {{3, 3}}, {{3, 3}}, {}}, {shape(0, {9}), small_out});
  test({"GridSample", {{"mode", S("bilinear")}, {"padding", S("zeros")}, {"align_corners", I(0)}}, {{1, 2, 4, 4}, {1, 3, 3, 2}}, {{1, 2, 3, 3}}, {}},
       {shape(1, {1, 3, 2, 2}), big_out, shape(0, {2, 4, 4})});
  Value none = N({});
  test({"LSTM", {{"hidden", I(3)}, {"direction", S("forward")}, {"activations", none}}, {{4, 1, 2}, {1, 12, 2}, {1, 12, 3}, {1, 24}}, {{4, 1, 1, 3}}, {}},
       {set("hidden", I(4)), shape(1, {1, 12, 1}), shape(2, {1, 12, 2}), shape(3, {1, 12}), small_out, set("direction", S("bidirectional")), set("hidden", I(0))});
  test({"Einsum", {{"equation", S("ij,jk->ik")}}, {{2, 3}, {3, 4}}, {{2, 4}}, {}}, {small_out, shape(1, {2, 4}), set("equation", S("ij,jkl->ik")), set("equation", S("ij...kl,jk->ik"))});
  test({"OneHot", {{"axis", I(1)}, {"depth", I(4)}, {"off", F(0)}, {"on", F(1)}}, {{3}}, {{3, 4}}, {}}, {set("depth", I(5)), set("axis", I(2)), shape(0, {2})});
  test({"LRN", {{"size", I(3)}, {"alpha", F(1)}, {"beta", F(1)}, {"bias", F(1)}}, {{1, 4, 2}}, {{1, 4, 2}}, {}}, {set("size", I(0)), shape(0, {8}), small_out});
  test({"Det", {}, {{2, 3, 3}}, {{2}}, {}}, {shape(0, {2, 3, 2}), shape(0, {9}), small_out});
  test({"MaxUnpool", {}, {{1, 1, 2}, {1, 1, 2}}, {{1, 1, 4}}, {0, 3}}, {[](Node& n) { n.index = {0, 4}; }, shape(1, {1, 1, 1})});

  // A pool on the NPU: a window or a stride the pooling unit does not have is the CPU's, not a fault of the file.
  const auto pool = [](Value k, Value stride, Value pads) {
    Value v;
    v.kind = Value::kMap;
    v.map = {{"k", k}, {"stride", stride}, {"pads", pads}};
    return rcdl::npu::poolOf(v);
  };
  const struct { int k, stride, pad; bool unit; } pools[] = {{3, 2, 1, true}, {8, 8, 7, true}, {2, 3, 0, false}, {9, 1, 4, false},
                                                             {3, 17, 1, false}, {17, 4, 2, false}, {17, 17, 0, false}, {20, 20, 0, false}, {64, 64, 8, false}};
  for (const auto& c : pools) {
    ++cases;
    try {
      const auto n = pool(I(c.k), I(c.stride), N({c.pad, c.pad, c.pad, c.pad}));
      if (n.k != c.k || n.stride != c.stride || n.right != c.pad || n.unit() != c.unit) ++bad, std::printf("NpuPool k %d stride %d: read wrongly\n", c.k, c.stride);
    } catch (const rcdl::Error& e) {
      ++bad, std::printf("NpuPool k %d stride %d: refused: %s\n", c.k, c.stride, e.what());
    }
  }
  const struct { Value k, stride, pads; } faulty[] = {{I(0), I(1), N({0, 0, 0, 0})}, {I(3), I(0), N({0, 0, 0, 0})}, {I(-3), I(1), N({0, 0, 0, 0})},
                                                      {I(3), I(-1), N({0, 0, 0, 0})}, {I(int64_t(1) << 40), I(1), N({0, 0, 0, 0})},
                                                      {I(3), I(1), N({1, 1, 1})}, {I(3), I(1), N({})}, {I(3), I(1), N({0, 0, 0, int64_t(1) << 33})}};
  for (const auto& c : faulty) {
    ++cases;
    try {
      pool(c.k, c.stride, c.pads);
      ++bad, std::printf("a faulty NpuPool: not refused\n");
    } catch (const rcdl::Error&) {
    }
  }

  // The file's tree itself: lists that go on and on, a count past the end, numbers that are none.
  const auto refused = [](const std::string& bytes, const char* what) {
    ++cases;
    try {
      Parser(bytes.data(), bytes.size()).parse();
    } catch (const rcdl::Error&) {
      return;
    }
    ++bad, std::printf("%s: not refused\n", what);
  };
  std::string deep;
  for (int k = 0; k < 1000000; ++k) deep += std::string("\x05\x01\x00\x00\x00", 5);
  refused(deep, "a million nested lists");
  refused(std::string("\x05\xff\xff\xff\xff", 5), "a list of 4 billion values");
  refused(std::string("\x04\xff\xff\xff\xff\xff\xff\xff\xff", 9), "a blob past the end");
  ++cases;
  try {
    F(1e300).asInt();
    ++bad, std::printf("1e300 taken for an integer\n");
  } catch (const rcdl::Error&) {
  }

  std::printf("npu_check_test: %d cases, %d failed\n", cases, bad);
  return bad ? 1 : 0;
}
