# A zone, and who has come and gone.
# entered + appeared - left - vanished = inside, always, for every class too.
string name
vision_msgs/Point2D[] corners  # its polygon, in pixels
int64 entered           # came in over the border
int64 left              # went out over it
int64 appeared          # were inside when first seen
int64 vanished          # were inside when last seen, and are missing
int64 inside            # now. One that is missing counts until it is given up
ZoneClassCount[] classes  # the same by class; they add up to the counts above
