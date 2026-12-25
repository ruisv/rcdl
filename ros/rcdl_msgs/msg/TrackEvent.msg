# Something a tracked object did at a counting line or a zone. One message per event.
#
# More event types may come: ignore a `type` you do not know. They will only ever come in addition
# to the ones below, so what is counted from these stays right.
# An object starts on the side it is first seen on, however close to the border: one first seen standing on a
# line can count once, when its box shifts beyond the node's `margin`.
# A value that is not known is NaN (or what its comment says).

uint8 LINE_IN=1         # crossed a line from its right side to its left, looking from its point a to b
uint8 LINE_OUT=2        # ... from its left side to its right
uint8 ZONE_ENTERED=10   # came into a zone over its border
uint8 ZONE_LEFT=11      # went out over its border
uint8 ZONE_APPEARED=12  # was inside when first seen
uint8 ZONE_VANISHED=13  # was inside when last seen, and has been missing for `forget_after` since

std_msgs/Header header  # of the tracks message that `bbox` and `score` are from: its stamp is a frame's,
                        # its frame_id names the source (the camera). For ZONE_VANISHED the last sighting:
                        # older than the events sent before it
builtin_interfaces/Time time  # when it happened: between two frames, so at or before header.stamp

uint8 type              # one of the above; 0 is never sent
string name             # the line or zone, as the node's parameters call it

string track_id         # as in the tracks message. Unique only until the tracker is restarted
string class_id         # what the object has been detected as most often so far; empty: no class
float64 score           # the detection's; NaN: it had none
vision_msgs/BoundingBox2D bbox   # the object's box in the frame of header.stamp, in pixels
vision_msgs/Point2D position     # where the object's counting point was at `time`, in pixels: on the line or
                                 # the border; for ZONE_APPEARED and ZONE_VANISHED, where it was seen
float64 dwell           # ZONE_LEFT, ZONE_VANISHED: how long it was inside, seconds; else NaN. At least
                        # so long, if the stay began with ZONE_APPEARED

int64 count             # events of this type at this line or zone since counting_since, with this one
int64 inside            # objects in the zone after this event; -1: a line

uint32 image_width      # the picture's size in pixels; 0: not known
uint32 image_height

builtin_interfaces/Time counting_since  # when the node began to count from zero: a start or a reset
uint64 seq              # 1, 2, 3 ... over all of the node's events since then. A gap: events were lost.
                        # Another counting_since, or a seq that goes back: the node began anew
