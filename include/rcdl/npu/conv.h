// SPDX-License-Identifier: Apache-2.0
//
// Open RKNPU backend: one quantized 2-D convolution, compiled to NPU register
// commands and run without librknnrt. Activations are uint8 asymmetric
// (scale, zero point); weights uint8 per tensor or per output channel; bias
// int32 at scale input*weight — the TFLite / ONNX QDQ convention.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcdl/npu/device.h"
#include "rcdl/npu/program.h"

namespace rcdl::npu {

struct QuantParam {
  float scale = 1.0f;
  int zero_point = 128;  // uint8 domain
};

/// The first layer of a vision model fed straight from an image: interleaved
/// 8-bit pixels (RGB888, or RGBA8888 / RGBX8888) the way RGA or a decoder
/// writes them, rows `stride` pixels apart. The NPU's input converter
/// normalises each channel, (x - mean[c]) / std[c], and quantizes the result
/// with Conv2dDesc::input before the convolution, so no CPU pass touches the
/// image. The 4th byte of a 4-byte pixel is read but ignored when in_c is 3.
struct PixelInput {
  bool enabled = false;
  int channels = 0;  // bytes per pixel in memory, 3 or 4; 0 = in_c
  int stride = 0;    // pixels from one row to the next; 0 = in_w
  float mean[4] = {0.f, 0.f, 0.f, 0.f};
  float std[4] = {1.f, 1.f, 1.f, 1.f};
};

/// A max pool run on the convolution's output as it leaves the DPU, in the
/// same NPU task: the convolution's own output never reaches memory.
struct FusedMaxPool {
  bool enabled = false;
  int kernel = 3, stride = 2;
  int pad_top = 1, pad_bottom = 1, pad_left = 1, pad_right = 1;
};

/// An activation after the convolution. Everything but ReLU runs through
/// the DPU's lookup table (sampled over [-8, 8], past that a slope: exact
/// for the functions that are linear or flat out there). kHardSigmoid is
/// clip(alpha x + beta, 0, 1); kLeakyRelu and kElu take alpha; kClip clamps
/// to [alpha, beta], both within [-8, 8] (ReLU6).
/// kExp: e^(alpha x), a softmax's exponential over inputs at or below 0.
/// kTable: any function, given by its values (Conv2dDesc::lut_table).
enum class Activation { kNone, kRelu, kSigmoid, kSilu, kHardSwish, kHardSigmoid, kLeakyRelu, kGelu, kTanh, kMish, kElu, kClip, kExp, kTable };

/// The lookup table of a sigmoid / SiLU layer. Inputs from -16384 to 0 index
/// `le`, from 0 to 16384 `lo`, 32 apart (513 entries each), values between
/// entries interpolated; below -16384 the output follows the LE underflow
/// slope from le[0], past 16384 the LO overflow slope from lo[512]
/// (scale / 2^shift per input unit). One input unit is `in_step` in real
/// terms, one output unit `out_step`.
struct LutTable {
  double in_step = 0, out_step = 0;
  std::vector<int16_t> le, lo;
  uint32_t le_uflow_scale = 0, le_uflow_shift = 0;
  uint32_t lo_oflow_scale = 0, lo_oflow_shift = 0;
};

struct Conv2dDesc {
  int in_h = 0, in_w = 0, in_c = 0;
  int out_c = 0;
  int kernel_h = 3, kernel_w = 3;
  int stride = 1;    // horizontal, and vertical unless stride_h is set
  int stride_h = 0;  // vertical; 0 = stride
  int pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
  bool depthwise = false;  // one filter per channel; out_c must equal in_c
  QuantParam input, weight, output;
  /// Per-output-channel weight quantization: out_c scales (and optionally
  /// out_c zero points, uint8 domain; empty = weight.zero_point for every
  /// channel). Empty = per tensor, `weight.scale`. The per-channel path
  /// requantizes in two steps, a 16-bit multiplier per channel and then the
  /// shared output converter (see Requant).
  std::vector<float> weight_scales;
  std::vector<int> weight_zero_points;
  /// max(0, x) before the output quantization (after the addition when
  /// `add` is set): a fused Conv + ReLU, or Conv + Add + ReLU.
  bool relu = false;
  /// A lookup-table activation (kRelu is the same as relu), with its
  /// parameters. Not combined with `add`.
  Activation activation = Activation::kNone;
  float act_alpha = 0, act_beta = 0;
  /// int8, a lookup-table activation: the output is act(x) * post_mul +
  /// post_add (a learnable affine block after it), in the output converter:
  /// one quantization, post_add to half an output step. post_mul > 0.
  float post_mul = 1.f, post_add = 0.f;
  /// Activation::kTable: the function at -8 + k / 64, k = 0 .. 1024 (the
  /// table's own points), in real units; act_alpha and act_beta its slopes
  /// below -8 and past 8 (real units per input unit, 0 or more). A compiler
  /// samples a chain of elementwise operators with it (Matcha's sin^2).
  std::vector<float> lut_table;
  // fp16 through the lookup table: the output's step (a power of two; 0 =
  // the function's own). The output holds the table's integers in it.
  float lut_out_step = 0.f;
  /// Adds a second tensor of the output's shape (a residual) to the
  /// convolution result before the ReLU and the output quantization, in
  /// real values: y = conv(x) + addend. `addend` is its quantization.
  bool add = false;
  QuantParam addend;
  /// fp16: multiply the convolution result by the addend tensor instead of
  /// adding it (an EW product; LayerNorm's d * rstd).
  bool add_mul = false;
  /// fp16 with `add`: the smaller of the result and the addend, not their
  /// sum (with relu, clip(x, 0, addend): a hard sigmoid in no table).
  bool add_min = false;
  /// ... or the larger (RK3576).
  bool add_max = false;
  /// With fp16: the 16-bit elements are bf16 instead (input, weights,
  /// output and processing; precision code 3): fp32's range, for sums of
  /// squares that pass fp16's 65504 (LayerNorm's variance).
  bool bf16 = false;
  /// With fp16 and in_c 1: the input holds one fp16 value per pixel, packed
  /// (no atom of 8): what a reduction across channels writes (the DPU's
  /// MINMAX_CTL). Read the vendor runtime's way, as an image of one-element
  /// pixels (CONV_CON1 NONALIGN_DMA, GROUP_LINE_OFF, ARGB_IN 8).
  bool packed_input = false;
  /// Max pooling of the result (after the ReLU), fused into the task. Needs
  /// the convolution to fit in one task. Padding takes no part in the max.
  FusedMaxPool max_pool;
  PixelInput pixels;  // input is an image the NPU converts itself
  /// Narrow tensors (16 channels or fewer) take two rows per row of 32
  /// channels: a 16-channel tensor read with a line stride of two rows and
  /// a channel-surface stride of one row is the same bytes as a 32-channel
  /// tensor of half the height, and the NPU computes in groups of 32
  /// channels. A convolution with a narrow output (and a narrow input, if
  /// it has one) runs as an equivalent convolution with a taller kernel and
  /// stride over that packed view (the weights rewritten, the tensors
  /// untouched), so the DPU writes half the rows. Applies when the output
  /// height is even (and the input's, to pack the input) and the
  /// convolution has no addend and no fused pool; false keeps the plain
  /// layout (for comparison).
  bool pack_rows = true;
  /// Float16 instead of int8 (the NPU's float path, what the vendor runtime
  /// runs an unquantized model on): input and output [C/8][H][W][8] fp16,
  /// `weights` fp16 bit patterns (OHWI, as uint16_t), `bias` float32 bit
  /// patterns. The quantization fields do not apply. Activation: none,
  /// ReLU, kLeakyRelu (act_alpha), or a PReLU with `prelu` (one slope per
  /// output channel). No addend, fused pool, pixel input or row packing.
  bool fp16 = false;
  /// A PReLU, one slope per output channel (fp16, and int8 without an
  /// addend: in the BN stage, as int16 round(slope * 2^14), so in [-2, 2)).
  std::vector<float> prelu;
  /// int8 PReLU with a slope outside [0, 1): the largest |value| before it,
  /// in real units (0 = unknown: then taken as 128 output steps over the
  /// smallest negative slope). Sizes how far the BS stage scales up.
  float prelu_in_absmax = 0.f;
  /// int8: output row y and column x scaled by row_scale[y] * col_scale[x]
  /// (one factor per output row / column; empty: all 1), on the
  /// accumulator before the output conversion. An average pool that
  /// excludes the padding its windows reach is a depthwise convolution of
  /// weights 1 / (kh kw) with kh / (rows it counts) and kw / (columns it
  /// counts) here. The tasks split where a factor changes (one core), each
  /// reading its own multipliers per channel.
  std::vector<float> row_scale, col_scale;
  /// int8: the accumulator itself as float32, sum((x - x_zp) * (w - w_zp))
  /// plus the bias (exact while its magnitude stays below 2^24), with no
  /// scale, activation or output quantization: the reader multiplies by
  /// input.scale * weight.scale. Its layout is [C/4][H][W][4] (16 bytes per
  /// 4 channels). Per-tensor weights; no addend, activation, PReLU, pool,
  /// row / column factors, image input or transposed convolution. A
  /// language model's linear layer with an input scale of its own every run.
  /// On an RK3576 also no bias, both zero points 128, and at most 6144 input
  /// channels for a 1x1.
  bool float_output = false;
  /// int4 x int4: inputs and weights of 4 bits (zero point 128 in the uint8
  /// domain, so values 120..135 for -8..7), the products' sum out as int16
  /// ([C/8][H][W][8], 16 bytes per 8 channels), with no scale or
  /// requantization. The NPU saturates the sum at int16: the caller keeps
  /// sum |x w| within it (input channels in blocks small enough for its
  /// weights). Inputs in [C/32][H][W][32] nibbles (two per byte, the lower
  /// channel in the low nibble). A 1x1 convolution, stride 1, no padding,
  /// per-tensor weights, nothing after it.
  bool int4 = false;
  /// int8: `weights` already holds signed int8 values (uint8 - 128, zero
  /// point 128) as raw bytes, so packing reads them directly without
  /// subtracting 128. Requires !fp16, weight.zero_point == 128 and
  /// empty weight_zero_points.
  bool signed_weights = false;
  /// When folding a single row, keep each group of output channels on the
  /// same core as before the fold. Cores can round an fp16 sum differently.
  bool keep_channel_split = false;
  /// Row stride in elements between consecutive output channels in `weights`
  /// for a 1x1 non-depthwise convolution (0 = kh * kw * in_c). Lets a K-split
  /// slice read directly from a wider [N, K] matrix without copying.
  size_t weight_row_stride = 0;

  /// A transposed convolution (ConvTranspose) of this stride on both axes,
  /// 0 = an ordinary one. The kernel must equal the stride and there is
  /// no padding (each input pixel becomes a deconv x deconv block of the
  /// output); `stride` stays 1. The weights are the convolution's
  /// [out_c][kh][kw][in_c] of the equivalent convolution over the input
  /// with zeros inserted, i.e. ConvTranspose's [in][out][kh][kw] with in
  /// and out swapped and the kernel rotated by 180 degrees.
  int deconv = 0;
  /// The vertical one when it differs (0: deconv): 1 with kernel_h 1 for a
  /// 1-D transposed convolution along the width.
  int deconv_h = 0;
  /// Dilation (atrous convolution): kernel_w x kernel_h taps, `dilation`
  /// columns and `dilation_h` rows apart (0: dilation), spanning
  /// extentW() x extentH() of the padded input. Up to 31 (CONV_CON3's
  /// ATROUS fields); not with a transposed convolution, pixel or packed input.
  int dilation = 1;
  int dilation_h = 0;
  int dilationH() const { return dilation_h ? dilation_h : dilation; }
  int extentW() const { return (kernel_w - 1) * dilation + 1; }
  int extentH() const { return (kernel_h - 1) * dilationH() + 1; }
  int strideH() const { return stride_h ? stride_h : stride; }
  int deconvH() const { return deconv_h ? deconv_h : deconv; }
  int outH() const {
    return deconv ? (in_h - 1) * deconvH() + kernel_h - pad_top - pad_bottom
                  : (in_h + pad_top + pad_bottom - extentH()) / strideH() + 1;
  }
  int outW() const {
    return deconv ? (in_w - 1) * deconv + kernel_w - pad_left - pad_right
                  : (in_w + pad_left + pad_right - extentW()) / stride + 1;
  }
};

/// The pixel conversion programmed for PixelInput, per channel:
///   q = clamp(((x * scale) >> shift) + offset, -128, 127) + 128
/// with x the 8-bit pixel and q the quantized normalised input.
struct PixelConvert {
  uint32_t scale[4] = {};
  uint32_t shift[4] = {};
  int32_t offset[4] = {};
};

/// The requantization programmed into the output converter:
///   q = clamp(((acc >> truncate) * scale) >> shift + offset, -128, 127) + 128
/// where acc = sum((x - x_zp) * (w - w_zp)) + bias. With per-channel weights
/// a 16-bit multiplier per channel comes first:
///   v = ((acc >> truncate) * mul[c]) >> 14
///   q = clamp((v * scale) >> shift + offset, -128, 127) + 128
///
/// With an addend `a` (uint8), before the ReLU and the output converter:
///   v += ((a - 128 + add_offset) * add_scale) >> add_shift
///
/// With a lookup-table activation (lut != 0) the per-channel multiplier
/// always applies, then a shared one, then the table; the output converter
/// takes the table's output:
///   v = ((acc >> truncate) * mul[c]) >> 14,  u = (v * bn_mul) >> bn_shift
///   q = clamp((LUT(u) * scale) >> shift + offset, -128, 127) + 128
struct Requant {
  uint32_t scale = 0;
  uint32_t shift = 0;
  int32_t offset = 0;
  uint32_t truncate = 0;
  std::vector<uint32_t> mul;  // per output channel; empty when per tensor
  uint32_t add_scale = 0, add_shift = 0;
  int32_t add_offset = 0;
  uint32_t bn_mul = 0, bn_shift = 14;
  int lut = 0;  // 0 none, 1 sigmoid, 2 SiLU
  // int8 LeakyReLU in the BN stage (PReLU mode): a negative v becomes
  // (v * prelu_mul) >> prelu_shift; 0 = not used.
  uint32_t prelu_mul = 0, prelu_shift = 0;
  // The per-channel multiply's shifts: a v >= 0 shifts by bs_shift, a
  // negative one by bs_neg_shift (14 and 14 but for the split PReLU below).
  uint32_t bs_shift = 14, bs_neg_shift = 14;
  // An int8 PReLU per channel: a negative v becomes
  // (v * round(alpha_c * 2^14)) >> slope_shift. 14 for slopes in [0, 1);
  // 0 with one outside, the 2^14 taken off before it in the BS stage:
  //   v = (acc * mul[c]) >> bs_shift          (v >= 0)
  //   v = (acc * mul[c]) >> (bs_shift + 14)   (v < 0), then * alpha_c * 2^14
  // (the vendor runtime's way: a negative slope times a negative value
  // multiplied first and shifted after saturates).
  uint32_t slope_shift = 14;
  // Desc::row_scale / col_scale: the distinct products, and per product
  // the multipliers per channel (mul is set_mul[0]).
  std::vector<float> set_factor;
  std::vector<std::vector<uint32_t>> set_mul;
};

class Conv2d {
 public:
  /// `weights`: OHWI uint8, i.e. [out_c][kh][kw][in_c] ([1][kh][kw][c] when
  /// depthwise). `bias`: int32[out_c], may be null. Runs on NPU core `core`,
  /// or with kAllCores on all three, each core a band of the output rows.
  Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights,
         const int32_t* bias, int core = 0);
  /// The same weights as `shared`, already on the NPU, for another input
  /// size (a language model's linear layer for one token and for a block of
  /// tokens): nothing is packed or copied, `shared` must outlive this one
  /// (or rather, its weights live as long as either convolution). The
  /// channels, kernel, precision and cores must match, without row packing.
  /// `weights` are the ones `shared` was built from: an int8 convolution
  /// reads them for its bias correction.
  Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights,
         const int32_t* bias, int core, const Conv2d& shared);
  ~Conv2d();
  Conv2d(Conv2d&&) noexcept;
  Conv2d& operator=(Conv2d&&) noexcept;

  /// NHWC uint8 in, NHWC uint8 out ([outH][outW][out_c]). With PixelInput the
  /// input is the image as the NPU reads it: in_h rows of `stride` pixels of
  /// `channels` bytes.
  void run(const uint8_t* input, uint8_t* output);

  /// Zero copy: read the input from `buffer` at byte `offset` (an imported
  /// dma-buf that RGA or a decoder wrote, say) instead of this convolution's
  /// own input buffer, in the layout run() would copy it into: the image as
  /// is for PixelInput, [C/16][H][W][16] int8 otherwise. `buffer` must stay
  /// alive while it is bound; nullptr goes back to the own buffer.
  void bindInput(const Buffer* buffer, size_t offset = 0);
  /// Where the convolution writes ([C/16][H][W][16] int8, the layout
  /// bindInput() reads: another convolution's input, in place). nullptr goes
  /// back to its own buffer. `buffer` must stay alive while it is bound.
  void bindOutput(const Buffer* buffer, size_t offset = 0);
  /// The addend of a convolution with `add`: an NPU tensor in the output's
  /// layout (another convolution's output, say). `buffer` must stay alive
  /// while it is bound; nullptr goes back to the own buffer setAddend() fills.
  void bindAddend(const Buffer* buffer, size_t offset = 0);
  /// Copies an NHWC uint8 addend ([outH][outW][out_c]) into the own addend
  /// buffer and binds it.
  void setAddend(const uint8_t* addend);
  /// Replaces the weights, in the constructor's layout, in place: the
  /// commands compiled for them stay valid (a matrix product of two
  /// activations takes one operand as weights, new every run). For fp16 and
  /// for int8 with unchanged scales; not with Conv2dDesc::pack_rows.
  void updateWeights(const uint8_t* weights);
  /// fp16: for each 16-bit weight of the NPU's layout, the index into the
  /// constructor's [out_c][kh][kw][in_c] it holds, -1 for padding. A caller
  /// that writes run-time weights itself computes where each comes from
  /// once, then writes them straight into weights16() and flushes them with
  /// syncWeights() (one pass, instead of updateWeights()' repack). Same
  /// constraints as updateWeights.
  std::vector<int32_t> weightOrder16() const;
  uint16_t* weights16();
  void syncWeights();
  /// fp16: the bias, one float32 per output channel, written in place and
  /// flushed with syncBiases() (a bias computed every run: a normalisation's
  /// shift).
  float* biasesF32();
  void syncBiases();
  /// Bytes the output occupies in the NPU's layout (an addend: the
  /// convolution's own output size, before a fused pool).
  size_t outputBytes() const;
  /// Bytes an addend occupies: the convolution's own output, before a fused pool.
  size_t addendBytes() const;
  /// The output's size: the convolution's, or the fused pool's.
  int outputHeight() const;
  int outputWidth() const;
  /// Runs on the bound input. The result stays in rawOutput().
  void run();
  /// True when the CPU must copy the input before the tasks run (an RK3576
  /// and an image whose rows are not whole in 16 pixels).
  bool needsPrepare() const;
  /// Makes that copy now; run() calls it, a Model calls it before its segment.
  void prepare();
  /// The tasks' register commands for the current bindings, to chain this
  /// convolution with other layers in one Program.
  std::vector<TaskCommands> commands() const;
  /// rawOutput() converted to NHWC uint8.
  void readOutput(uint8_t* output) const;
  /// Bytes the input occupies in the NPU's layout (what bindInput() needs).
  size_t inputBytes() const;

  const Conv2dDesc& desc() const;
  /// The convolution the NPU runs: desc(), or with Conv2dDesc::pack_rows in
  /// effect its row-packed equivalent (32 channels, half the rows, a taller
  /// kernel and stride).
  const Conv2dDesc& npuDesc() const;
  /// Rows of the input / output tensor packed into one NPU row (1 or 2).
  int inputRowPack() const;
  int outputRowPack() const;
  const Requant& requant() const;
  const PixelConvert& pixelConvert() const;
  /// The lookup table this layer uses (empty tables when it has none).
  const LutTable& lutTable() const;
  int taskCount() const;
  /// Wall time of the last run()'s NPU submission (the blocking ioctl: arm,
  /// execute, interrupt), in microseconds. Excludes the layout conversion.
  double lastNpuUs() const;
  /// The register-command words of every task, for debugging.
  std::vector<uint64_t> regcmdWords() const;
  /// The output tensor exactly as the NPU left it ([C/16][H][W][16] int8).
  const Buffer& rawOutput() const;

 private:
  struct Impl;
  Conv2d(const Device& dev, const Conv2dDesc& desc, const uint8_t* weights, const int32_t* bias, int core,
         const Impl* shared);
  std::unique_ptr<Impl> p_;
};

}  // namespace rcdl::npu
