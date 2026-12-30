# What has been counted at every line and zone of a node. Sent when a count changes, and when
# counting begins (all zero). It is complete: nothing has to be added up from earlier ones.

std_msgs/Header header  # of the last tracks message counted; frame_id names the source (the camera).
                        # Before there was one: counting_since, and an empty frame_id
builtin_interfaces/Time counting_since  # when the node began to count from zero: a start or a reset
uint64 seq              # the last TrackEvent that is counted here; 0: none yet
int64 messages_lost     # tracks messages that did not arrive since the last start or reset (counting_since):
                        # the counting node was held up, or the network. Above 0 the counts may be too
                        # low: what happened meanwhile may be missing. -1: not known (the ROS
                        # middleware does not number its messages)

uint32 image_width      # the picture's size in pixels; 0: not known
uint32 image_height

LineCount[] lines       # in the order of the node's parameters
ZoneCount[] zones
