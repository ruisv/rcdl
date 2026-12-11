# A frame whose pixels stay where they are: in a dma-buf at its publisher.
#
# This message says which frame and what it looks like; rcdl_transport hands
# the buffer itself to subscribers on the same machine (the same frame object
# inside one process, a file descriptor over the publisher's channel in
# another). Subscribers that do not know rcdl_transport use the plain
# sensor_msgs/Image topic beside this one.

std_msgs/Header header

uint32 width
uint32 height
uint32 wstride        # the row stride, in pixels
uint32 hstride        # the plane height, in rows
string format         # RCDL's pixel format name: NV12, BGR888, RGB888, GRAY8, ...
string yuv_range      # a YUV frame's levels: "full", "studio", or "auto" (not known: studio swing is assumed)
string yuv_matrix     # its colour matrix: "bt601", "bt709", or "auto" (not known: BT.601 is assumed)
uint64 size           # the buffer's bytes
bool below_4g         # the buffer is known to lie below 4 GB (what some RGA cores need)

uint64 token          # the frame's number at its publisher
string endpoint       # the publisher's frame channel (a Unix socket name)
string host           # the machine that channel is on
