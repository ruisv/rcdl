// SPDX-License-Identifier: Apache-2.0
//
// rcdl_ros::FaceDetector: faces on the NPU (RetinaFace), and, with a
// recognition model and a gallery, whose they are (ArcFace, LVFace). Frames in
// on `image`; out:
//   faces       rcdl_msgs/PoseDetectionArray: each face's box and five landmarks (eyes,
//               nose, mouth corners; the viewer's left first)
//   detections  vision_msgs/Detection2DArray: the same boxes (for overlay, a tracker)
// Both with the frame's header. Without a gallery a face's result is ("face",
// the detector's score). With one it is (the person's name, the similarity of
// the best match) when that similarity reaches `match_threshold`, ("unknown",
// that similarity) otherwise; the detector's score follows as ("face", score).
//
// The gallery is a directory of photos: `<name>.jpg` (or .png), or `<name>/`
// holding several photos of one person. The biggest face in each photo is the
// person's.
//
// Parameters:
//   model (string)                  a face detection model (RetinaFace), .rnpu or .rknn
//   score_threshold (double, 0.5)   nms_threshold (double, 0.4) max_detections (int, 100)
//   recognition_model (string, "")  an identity model (ArcFace R50, LVFace-T), .rnpu or .rknn
//   recognition_input (string, "rgb888")  its channel order
//   gallery (string, "")            the directory of known faces (needs recognition_model)
//   match_threshold (double, 0.4)   cosine similarity a match needs
//   model_input (string, "bgr888")  RetinaFace is trained on BGR
//   npu_core (int, -1) transport (string, "auto") report_period (double, 5.0) autostart (bool, true)
#include <algorithm>
#include <filesystem>

#include "common.hpp"
#include "rcdl_msgs/msg/pose_detection_array.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#ifdef RCDL_HAVE_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

namespace rcdl_ros {

class FaceDetector : public ModelNode {
 public:
  explicit FaceDetector(const rclcpp::NodeOptions& options)
      : ModelNode("face_detector", options, "a face detection model (RetinaFace)", "bgr888") {
    declare_parameter<double>("score_threshold", 0.5);
    declare_parameter<double>("nms_threshold", 0.4);
    declare_parameter<int>("max_detections", 100);
    declare_parameter<std::string>("recognition_model", "");
    declare_parameter<std::string>("recognition_input", "rgb888");
    declare_parameter<std::string>("gallery", "");
    declare_parameter<double>("match_threshold", 0.4);
    start();
  }

 private:
  void load() override {
    rcdl::FaceConfig cfg;
    cfg.conf_thresh = float(get_parameter("score_threshold").as_double());
    cfg.iou_thresh = float(get_parameter("nms_threshold").as_double());
    cfg.max_faces = int(get_parameter("max_detections").as_int());
    match_ = float(get_parameter("match_threshold").as_double());
    input_ = std::make_unique<ModelInput>(engine(), format());
    task_ = std::make_unique<rcdl::FaceDetector>(engine(), cfg);
    const std::string rec = get_parameter("recognition_model").as_string();
    const std::string gallery = get_parameter("gallery").as_string();
    if (!gallery.empty() && rec.empty()) throw std::runtime_error("face_detector: a gallery needs recognition_model");
    if (!rec.empty()) {
      rec_engine_ = std::make_unique<rcdl::Engine>(rec, engineOptions());
      rcdl::FaceRecogConfig rc;
      rc.model_input = modelInput(get_parameter("recognition_input").as_string());
      recognizer_ = std::make_unique<rcdl::FaceRecognizer>(*rec_engine_, rc);
      bank_ = std::make_unique<rcdl::EmbeddingBank>();
      if (!gallery.empty()) loadGallery(gallery);
    }
    face_pub_ = publisher<rcdl_msgs::msg::PoseDetectionArray>("faces", rclcpp::QoS(10).reliable());
    det_pub_ = publisher<vision_msgs::msg::Detection2DArray>("detections", rclcpp::QoS(10).reliable());
    const std::string known = bank_ ? ", " + std::to_string(bank_->size()) + " known faces" : "";
    RCLCPP_INFO(get_logger(), "%s: input %dx%d%s", modelPath().c_str(), input_->width(), input_->height(),
                known.c_str());
  }
  void unload() override {
    face_pub_.reset();
    det_pub_.reset();
    task_.reset();
    input_.reset();
    recognizer_.reset();
    rec_engine_.reset();
    bank_.reset();
    bgr_ = rcdl::Image();
  }

  // Every photo's biggest face, embedded, under the photo's name (or its directory's).
  void loadGallery(const std::string& dir) {
#ifdef RCDL_HAVE_OPENCV
    namespace fs = std::filesystem;
    if (!fs::is_directory(dir)) throw std::runtime_error("face_detector: no such directory: " + dir);
    std::vector<std::pair<std::string, fs::path>> photos;
    auto is_photo = [](const fs::path& p) {
      std::string e = p.extension().string();
      std::transform(e.begin(), e.end(), e.begin(), ::tolower);
      return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp";
    };
    for (const auto& e : fs::directory_iterator(dir)) {
      if (e.is_directory()) {
        for (const auto& f : fs::directory_iterator(e.path()))
          if (is_photo(f.path())) photos.emplace_back(e.path().filename().string(), f.path());
      } else if (is_photo(e.path())) {
        photos.emplace_back(e.path().stem().string(), e.path());
      }
    }
    std::sort(photos.begin(), photos.end());
    for (const auto& [name, path] : photos) {
      cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
      if (img.empty() || !img.isContinuous()) {
        RCLCPP_WARN(get_logger(), "gallery: cannot read %s", path.c_str());
        continue;
      }
      const rcdl::ImageView v = rcdl::hostView(img.data, img.cols, img.rows, rcdl::PixelFormat::BGR888);
      const std::vector<rcdl::FaceDetection> faces = task_->postprocess(input_->run(v));
      auto big = std::max_element(faces.begin(), faces.end(), [](const auto& a, const auto& b) {
        return (a.x2 - a.x1) * (a.y2 - a.y1) < (b.x2 - b.x1) * (b.y2 - b.y1);
      });
      if (big == faces.end()) {
        RCLCPP_WARN(get_logger(), "gallery: no face in %s", path.c_str());
        continue;
      }
      bank_->add(recognizer_->embed(v, landmarks(*big).data()), name);
    }
    if (bank_->size() == 0) throw std::runtime_error("face_detector: no face in the gallery " + dir);
#else
    (void)dir;
    throw std::runtime_error("face_detector: this build of RCDL has no OpenCV to read the gallery's photos");
#endif
  }

  static std::array<float, 10> landmarks(const rcdl::FaceDetection& f) {
    std::array<float, 10> lm{};
    for (std::size_t i = 0; i < 5 && i < f.landmarks.size(); ++i) {
      lm[2 * i] = f.landmarks[i].first;
      lm[2 * i + 1] = f.landmarks[i].second;
    }
    return lm;
  }

  bool process(rcdl_transport::FramePtr frame) override {
    const std::vector<rcdl::FaceDetection> found = task_->postprocess(input_->run(frame->view));
    std::vector<rcdl::EmbedMatch> who(found.size());
    if (bank_ && bank_->size() > 0 && !found.empty()) {
      // The identity model aligns each face on the CPU: the frame, as packed BGR (RGA converts it).
      const rcdl::ImageView& v = frame->view;
      if (bgr_.width() != v.width || bgr_.height() != v.height)
        bgr_ = rcdl::Image::alloc(v.width, v.height, rcdl::PixelFormat::BGR888);
      rcdl::cvtColor(bgr_.deviceView(), v, rcdl::PreprocBackend::Auto, rcdl::YuvRange::kStudioToFull);
      bgr_.syncStart(true, false);
      const rcdl::ImageView host = bgr_.view();
      try {
        for (std::size_t i = 0; i < found.size(); ++i) {
          const std::vector<rcdl::EmbedMatch> m = bank_->search(recognizer_->embed(host, landmarks(found[i]).data()), 1);
          if (!m.empty()) who[i] = m[0];
        }
      } catch (...) {
        bgr_.syncEnd(true, false);
        throw;
      }
      bgr_.syncEnd(true, false);
    }
    auto faces = std::make_unique<rcdl_msgs::msg::PoseDetectionArray>();
    auto dets = std::make_unique<vision_msgs::msg::Detection2DArray>();
    faces->header = dets->header = frame->header;
    frame.reset();
    for (std::size_t i = 0; i < found.size(); ++i) {
      const rcdl::FaceDetection& f = found[i];
      rcdl_msgs::msg::PoseDetection m;
      m.detection = toMessage(faces->header, f.x1, f.y1, f.x2, f.y2, "face", f.score);
      if (bank_ && bank_->size() > 0) {
        vision_msgs::msg::ObjectHypothesisWithPose h;
        h.hypothesis.class_id = who[i].score >= match_ ? who[i].label : "unknown";
        h.hypothesis.score = who[i].score;
        m.detection.results.insert(m.detection.results.begin(), h);
      }
      for (const auto& [x, y] : f.landmarks) {
        rcdl_msgs::msg::Keypoint2D k;
        k.x = x;
        k.y = y;
        k.score = f.score;
        m.keypoints.push_back(k);
      }
      dets->detections.push_back(m.detection);
      faces->poses.push_back(std::move(m));
    }
    face_pub_->publish(std::move(faces));
    det_pub_->publish(std::move(dets));
    return true;
  }

  float match_ = 0.4f;
  std::unique_ptr<ModelInput> input_;
  std::unique_ptr<rcdl::FaceDetector> task_;
  std::unique_ptr<rcdl::Engine> rec_engine_;
  std::unique_ptr<rcdl::FaceRecognizer> recognizer_;
  std::unique_ptr<rcdl::EmbeddingBank> bank_;
  rcdl::Image bgr_;
  rclcpp::Publisher<rcdl_msgs::msg::PoseDetectionArray>::SharedPtr face_pub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
};

}  // namespace rcdl_ros

RCLCPP_COMPONENTS_REGISTER_NODE(rcdl_ros::FaceDetector)
