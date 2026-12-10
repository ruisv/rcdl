// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::TextReader: text in the picture, read on the NPU (PP-OCR: a
// detector finds the lines, a recognizer reads each). Frames in on `image`;
// out on `text`, an rcdl_msgs/TextLineArray (each line's quadrilateral, what it
// says, both confidences; top to bottom), with the frame's header.
//
// The detector takes the frame's dma-buf through RGA like every model node.
// Each line is then cut out of the frame and turned upright (RGA converts the
// frame to BGR once, the CPU warps each quadrilateral), optionally turned the
// right way up by a direction model, and fitted to the recognizer's input the
// way PP-OCR does (scaled to its height, padded on the right).
//
// Parameters:
//   model (string)                    a text detection model (PP-OCR det), .rnpu or .rknn
//   recognition_model (string)        a text recognition model (PP-OCR rec)
//   dictionary (string)               its character list (ppocr_keys_*.txt), one a line
//   paddle_special (bool, false)      the dictionary is a bare ppocr_keys file: add the blank and the space
//   recognition_softmax (bool, false) true for a recognizer exported without its softmax (v5, v6 "_logits")
//   recognition_input (string, "rgb888")  input_scale (double, 1/255) input_shift (double, 0): for a float input
//   angle_model (string, "")          a direction model (PP-OCR cls): lines upside down are turned over
//   angle_threshold (double, 0.9)
//   bin_threshold (double, 0.3) box_threshold (double, 0.6) unclip_ratio (double, 1.5): the detector's
//   model_input (string, "rgb888")    npu_core (int, -1) transport (string, "auto") report_period (double, 5.0)
//   autostart (bool, true)
#include <algorithm>
#include <cmath>

#include "common.hpp"
#include "rcdl_msgs/msg/text_line_array.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#ifdef RCDL_HAVE_OPENCV
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>  // (OpenCV 5 keeps getPerspectiveTransform here)
#endif
#endif

namespace rcdl_ros {

namespace {

constexpr int kRgaMinBlitWidth = 96;  // (narrower than this, the CPU resizes: RGA's lower limit)

// A model whose input is one text line, fitted as PP-OCR does it: scaled to the input's height,
// the width capped at the input's, anchored left, the rest padded. Into host memory, handed
// over with setInput: the padding is a CPU write, never into a buffer RGA writes too.
class LineInput {
 public:
  LineInput(rcdl::Engine& engine, rcdl::PixelFormat format, std::uint8_t pad, float scale = 1.0f, float shift = 0.0f)
      : engine_(engine), format_(format), pad_(pad), scale_(scale), shift_(shift) {
    const rcdl::TensorInfo& a = engine.inputAttr(0);
    if (a.n_dims != 4u || a.fmt != rcdl::TensorFormat::NHWC)
      throw std::runtime_error("text_reader: " + engine.path() + ": input 0 is not an NHWC image");
    h_ = int(a.dims[1]);
    w_ = int(a.dims[2]);
    host_.resize(rcdl::imageBytes(format, w_, h_));
    float_ = engine.inputType(0) == rcdl::TensorType::Float32;
    if (float_) floats_.resize(host_.size());
  }
  void run(const rcdl::ImageView& src) {
    rcdl::ImageView dst = rcdl::hostView(host_.data(), w_, h_, format_);
    dst.size = host_.size();
    const int fit = rcdl::ocrLineFitWidth(src.width, src.height, w_, h_);
    if (fit < w_) {
      std::fill(host_.begin(), host_.end(), pad_);
      dst.width = fit;
      dst.wstride = w_;
    }
    const rcdl::PreprocBackend b = dst.width < kRgaMinBlitWidth ? rcdl::PreprocBackend::Cpu : rcdl::PreprocBackend::Auto;
    rcdl::resize(dst, src, b, rcdl::YuvRange::kStudioToFull);
    if (float_) {
      for (std::size_t i = 0; i < host_.size(); ++i) floats_[i] = float(host_[i]) * scale_ + shift_;
      engine_.setInput(0, floats_.data(), floats_.size() * sizeof(float));
    } else {
      engine_.setInput(0, host_.data(), host_.size());
    }
    engine_.infer();
  }

 private:
  rcdl::Engine& engine_;
  rcdl::PixelFormat format_;
  std::uint8_t pad_;
  float scale_, shift_;
  int w_ = 0, h_ = 0;
  bool float_ = false;
  std::vector<std::uint8_t> host_;
  std::vector<float> floats_;
};

}  // namespace

class TextReader : public ModelNode {
 public:
  explicit TextReader(const rclcpp::NodeOptions& options)
      : ModelNode("text_reader", options, "a text detection model (PP-OCR det)") {
    declare_parameter<std::string>("recognition_model", "");
    declare_parameter<std::string>("dictionary", "");
    declare_parameter<bool>("paddle_special", false);
    declare_parameter<bool>("recognition_softmax", false);
    declare_parameter<std::string>("recognition_input", "rgb888");
    declare_parameter<double>("input_scale", 1.0 / 255.0);
    declare_parameter<double>("input_shift", 0.0);
    declare_parameter<std::string>("angle_model", "");
    declare_parameter<double>("angle_threshold", 0.9);
    const rcdl::OcrDetConfig d;
    declare_parameter<double>("bin_threshold", d.bin_thresh);
    declare_parameter<double>("box_threshold", d.box_thresh);
    declare_parameter<double>("unclip_ratio", d.unclip_ratio);
    start();
  }

 private:
  void load() override {
#ifndef RCDL_HAVE_OPENCV
    throw std::runtime_error("text_reader: this build of RCDL has no OpenCV (it cuts the lines out)");
#endif
    const std::string rec = get_parameter("recognition_model").as_string();
    const std::string dict = get_parameter("dictionary").as_string();
    if (rec.empty() || dict.empty())
      throw std::runtime_error("text_reader: set recognition_model and dictionary (a PP-OCR rec model, its keys)");
    rcdl::OcrDetConfig dc;
    dc.bin_thresh = float(get_parameter("bin_threshold").as_double());
    dc.box_thresh = float(get_parameter("box_threshold").as_double());
    dc.unclip_ratio = float(get_parameter("unclip_ratio").as_double());
    input_ = std::make_unique<ModelInput>(engine(), format());
    detector_ = std::make_unique<rcdl::TextDetector>(engine(), dc);
    rec_engine_ = std::make_unique<rcdl::Engine>(rec, engineOptions());
    rcdl::OcrRecConfig rc;
    rc.apply_softmax = get_parameter("recognition_softmax").as_bool();
    recognizer_ = std::make_unique<rcdl::TextRecognizer>(
        *rec_engine_, rcdl::loadCharDict(dict, get_parameter("paddle_special").as_bool()), rc);
    line_ = std::make_unique<LineInput>(*rec_engine_, modelInput(get_parameter("recognition_input").as_string()), 0,
                                        float(get_parameter("input_scale").as_double()),
                                        float(get_parameter("input_shift").as_double()));
    const std::string angle = get_parameter("angle_model").as_string();
    if (!angle.empty()) {
      angle_engine_ = std::make_unique<rcdl::Engine>(angle, engineOptions());
      angle_ = std::make_unique<rcdl::TextAngleClassifier>(*angle_engine_,
                                                           float(get_parameter("angle_threshold").as_double()));
      angle_line_ = std::make_unique<LineInput>(*angle_engine_, rcdl::PixelFormat::BGR888, 0);
    }
    pub_ = publisher<rcdl_msgs::msg::TextLineArray>("text", rclcpp::QoS(10).reliable());
    RCLCPP_INFO(get_logger(), "%s: input %dx%d; %s%s%s", modelPath().c_str(), input_->width(), input_->height(),
                rec.c_str(), angle.empty() ? "" : ", direction by ", angle.c_str());
  }
  void unload() override {
    pub_.reset();
    angle_line_.reset();
    angle_.reset();
    angle_engine_.reset();
    line_.reset();
    recognizer_.reset();
    rec_engine_.reset();
    detector_.reset();
    input_.reset();
    bgr_ = rcdl::Image();
  }

  bool process(rcdl_transport::FramePtr frame) override {
    std::vector<rcdl::TextBox> boxes = detector_->postprocess(input_->run(frame->view));
    std::stable_sort(boxes.begin(), boxes.end(), [](const rcdl::TextBox& a, const rcdl::TextBox& b) {
      return a.y1 != b.y1 ? a.y1 < b.y1 : a.x1 < b.x1;
    });
    auto out = std::make_unique<rcdl_msgs::msg::TextLineArray>();
    out->header = frame->header;
#ifdef RCDL_HAVE_OPENCV
    if (!boxes.empty()) {
      const rcdl::ImageView& v = frame->view;
      if (bgr_.width() != v.width || bgr_.height() != v.height)
        bgr_ = rcdl::Image::alloc(v.width, v.height, rcdl::PixelFormat::BGR888);
      rcdl::cvtColor(bgr_.deviceView(), v, rcdl::PreprocBackend::Auto, rcdl::YuvRange::kStudioToFull);
      frame.reset();  // (the lines come from the copy)
      bgr_.syncStart(true, false);
      const rcdl::ImageView host = bgr_.view();
      const cv::Mat img(host.height, host.width, CV_8UC3, host.data, host.rowBytes());
      try {
        for (const rcdl::TextBox& b : boxes) read(img, b, *out);
      } catch (...) {
        bgr_.syncEnd(true, false);
        throw;
      }
      bgr_.syncEnd(true, false);
    }
#endif
    frame.reset();
    pub_->publish(std::move(out));
    return true;
  }

#ifdef RCDL_HAVE_OPENCV
  // One line: cut out and turned upright, turned over if the direction model says so, read.
  void read(const cv::Mat& img, const rcdl::TextBox& b, rcdl_msgs::msg::TextLineArray& out) {
    const cv::Point2f p[4] = {{b.pts[0], b.pts[1]}, {b.pts[2], b.pts[3]}, {b.pts[4], b.pts[5]}, {b.pts[6], b.pts[7]}};
    auto len = [](cv::Point2f a, cv::Point2f c) { return std::sqrt((a.x - c.x) * (a.x - c.x) + (a.y - c.y) * (a.y - c.y)); };
    // (rounded half to even, as the library's own example does it in Python)
    const int w = int(std::nearbyint(std::max(len(p[0], p[1]), len(p[3], p[2]))));
    const int h = int(std::nearbyint(std::max(len(p[0], p[3]), len(p[1], p[2]))));
    const cv::Point2f dst[4] = {{0.f, 0.f}, {float(w), 0.f}, {float(w), float(h)}, {0.f, float(h)}};
    cv::Mat crop;
    cv::warpPerspective(img, crop, cv::getPerspectiveTransform(p, dst), cv::Size(std::max(w, 1), std::max(h, 1)));
    if (crop.rows < 4 || crop.cols < 4) return;
    if (angle_) {
      angle_line_->run(rcdl::hostView(crop.data, crop.cols, crop.rows, rcdl::PixelFormat::BGR888));
      if (angle_->postprocess().flip180) cv::rotate(crop, crop, cv::ROTATE_180);
    }
    line_->run(rcdl::hostView(crop.data, crop.cols, crop.rows, rcdl::PixelFormat::BGR888));
    const rcdl::TextLine t = recognizer_->postprocess();
    if (t.text.empty()) return;
    rcdl_msgs::msg::TextLine m;
    std::copy(b.pts, b.pts + 8, m.corners.begin());
    m.text = t.text;
    m.score = t.score;
    m.box_score = b.score;
    out.lines.push_back(std::move(m));
  }
#endif

  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::TextDetector> detector_;
  std::unique_ptr<rcdl::Engine> rec_engine_, angle_engine_;
  std::unique_ptr<rcdl::TextRecognizer> recognizer_;
  std::unique_ptr<rcdl::TextAngleClassifier> angle_;
  std::unique_ptr<LineInput> line_, angle_line_;
  rcdl::Image bgr_;
  rclcpp::Publisher<rcdl_msgs::msg::TextLineArray>::SharedPtr pub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::TextReader)
