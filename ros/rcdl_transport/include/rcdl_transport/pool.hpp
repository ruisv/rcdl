// SPDX-License-Identifier: Apache-2.0
//
// Buffers for a node that makes frames of its own (a converter, an overlay):
// a few dma-buf images, each given out as a frame and taken back when the
// last holder of that frame, in this process or another, lets go of it.
#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "rcdl/preproc/image.h"
#include "rcdl_transport/frame.hpp"

namespace rcdl_transport {

class FramePool : public std::enable_shared_from_this<FramePool> {
 public:
  /// Images of one shape; `limit` of them at most (0: no limit).
  static std::shared_ptr<FramePool> create(int width, int height, rcdl::PixelFormat format, std::size_t limit = 8) {
    return std::shared_ptr<FramePool>(new FramePool(width, height, format, limit));
  }
  int width() const { return width_; }
  int height() const { return height_; }
  rcdl::PixelFormat format() const { return format_; }

  /// An image to write a frame into, or null when all `limit` are in use
  /// (a subscriber holds them: skip this frame). Wrap it with frame() once written.
  std::shared_ptr<rcdl::Image> acquire() {
    std::unique_ptr<rcdl::Image> img;
    {
      std::lock_guard<std::mutex> g(mu_);
      if (!free_.empty()) {
        img = std::move(free_.back());
        free_.pop_back();
      } else if (limit_ && made_ >= limit_) {
        return nullptr;
      } else {
        ++made_;
      }
    }
    if (!img) img = std::make_unique<rcdl::Image>(rcdl::Image::alloc(width_, height_, format_));
    std::weak_ptr<FramePool> self = shared_from_this();
    return std::shared_ptr<rcdl::Image>(img.release(), [self](rcdl::Image* p) {
      std::unique_ptr<rcdl::Image> back(p);
      if (auto pool = self.lock()) {
        std::lock_guard<std::mutex> g(pool->mu_);
        pool->free_.push_back(std::move(back));
      }
    });
  }
  /// The written image as a frame; a YUV one with what is known of its levels and matrix.
  static FramePtr frame(const std_msgs::msg::Header& header, std::shared_ptr<rcdl::Image> image,
                        rcdl::YuvColorSpace yuv = rcdl::YuvColorSpace()) {
    auto f = std::make_shared<Frame>();
    f->header = header;
    f->view = image->deviceView();
    f->view.data = nullptr;
    f->view.yuv_range = yuv.range;
    f->view.yuv_matrix = yuv.matrix;
    f->owner = std::move(image);
    return f;
  }

 private:
  FramePool(int w, int h, rcdl::PixelFormat f, std::size_t limit) : width_(w), height_(h), format_(f), limit_(limit) {}
  int width_, height_;
  rcdl::PixelFormat format_;
  std::size_t limit_, made_ = 0;
  std::mutex mu_;
  std::vector<std::unique_ptr<rcdl::Image>> free_;
};

}  // namespace rcdl_transport
