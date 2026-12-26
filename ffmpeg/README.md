# ffmpeg-rcdl

FFmpeg with the board's hardware in it: the video decoder and encoder (MPP),
RGA, and detection and classification on the NPU, through RCDL. One command takes a camera's
stream, detects on every frame, draws the boxes and encodes the result, and no
frame leaves the hardware's dma-bufs on the way:

```bash
ffmpeg-rcdl -c:v h264_rkmpp -i "rtsp://user:password@camera/stream" \
  -vf "dnn_detect=dnn_backend=rcdl:model=yolo11n_rk3588.rnpu:labels=data/coco_labels.txt:confidence=0.4,drawbox_rcdl" \
  -c:v h264_rkmpp -b:v 6M out.mp4
```

| | |
|---|---|
| `h264_rkmpp`, `hevc_rkmpp`, `vp8_rkmpp`, `vp9_rkmpp` (decoders), `h264_rkmpp`, `hevc_rkmpp` (encoders) | FFmpeg's own, on the board's MPP; DRM_PRIME frames (dma-bufs) out of the decoders and into the encoders |
| `dnn_detect=dnn_backend=rcdl:model=...` | detection on the NPU: any detection model RCDL runs (`.rnpu`, or `.rknn` on the vendor runtime). The frame goes into the model's input by RGA, a DRM_PRIME frame by its dma-buf. Boxes become the frame's detection side data (`labels=` a file of class names, one a line, such as `data/coco_labels.txt`; `confidence=` the threshold). Backend options: `score` (the model's own threshold, 0.1), `iou` (NMS, 0.45), `npu_core` (-1 any, 0, 1, 2) |
| `dnn_classify=dnn_backend=rcdl:model=...` | classification on the NPU, of the boxes a `dnn_detect` before it found (`target=person`: only those with that label): each box is cropped by RGA straight into the model's input, stretched to its size (the CPU takes a box RGA cannot, such as one under its smallest size), and the best class is added to the box (`labels=`, `confidence=` as above, default 0.5). The model: one image input, one score vector out (logits or probabilities). A box at the frame's edge is clipped, not skipped. Backend option: `npu_core` |
| `drawbox_rcdl=color=lime:thickness=3` | outlines those boxes, on DRM_PRIME frames too (software frames as well) |
| `scale_rcdl=w=1280:h=-2[:format=rgb24][:letterbox=1]` | DRM_PRIME frames scaled and converted by RGA (the CPU where RGA cannot) |

Your user needs access to the NPU, RGA, the codecs and every node in
`/dev/dma_heap/` ([permissions](../docs/INSTALL.md#permissions)).

Detection, then the class of each person:

```bash
ffmpeg-rcdl -c:v h264_rkmpp -i in.mp4 -vf "dnn_detect=dnn_backend=rcdl:model=yolo11n_rk3588.rnpu:labels=data/coco_labels.txt,\
dnn_classify=dnn_backend=rcdl:model=resnet18_rk3588.rnpu:target=person:labels=imagenet_labels.txt,showinfo" -f null -
```

Software filters take DRM_PRIME frames after `hwdownload,format=nv12`. A
frame's colour range and matrix (`color_range`, `colorspace`) say how RCDL
converts it, as everywhere in RCDL: an IP camera's full-range BT.709 is
converted as such.

## Install

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge ffmpeg-rcdl
ffmpeg-rcdl -hide_banner -filters | grep rcdl
```

The package brings `ffmpeg-rcdl` and `ffprobe-rcdl` and depends on `librcdl`
of the same version. It is built without the optional libraries a full FFmpeg
links (no TLS, so no `rtsps://` or `https://`, and no x264): build it
yourself, as below, for those.

## Build

On the board, with RCDL installed (its conda package, or a build of it
installed into a prefix) and MPP's and libdrm's development files:

```bash
RCDL_PREFIX=$CONDA_PREFIX ffmpeg/build.sh      # FFmpeg n9.1, patched, into ffmpeg/build/install
ffmpeg/build/install/bin/ffmpeg-rcdl -hide_banner -filters | grep rcdl
```

`build.sh` fetches FFmpeg's sources (`FFMPEG_VERSION`, default `n9.1`),
applies `rcdl.patch` (configure's `--enable-librcdl`, the filter list, the DNN
interface, and for the rkmpp codecs that MPP's threads take no signals),
copies the sources in `rcdl/` in and builds the programs
`ffmpeg-rcdl` and `ffprobe-rcdl`. FFmpeg's libraries are linked in statically,
so the programs live beside another FFmpeg (conda's, the system's) without
conflict. More configure options go after the script's name.

## License

The files in this directory are part of FFmpeg's sources once copied in, and
are under FFmpeg's license, the GNU Lesser General Public License version 2.1
or later (see the headers). The programs `build.sh` makes are LGPL version 3:
FFmpeg's rkmpp codecs need `--enable-version3`, MPP being Apache-2.0. The
default build enables no GPL component; adding one (`--enable-gpl
--enable-libx264`) makes the programs GPL.
