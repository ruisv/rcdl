# A counting line and what has crossed it.
string name
vision_msgs/Point2D a   # the line, in pixels
vision_msgs/Point2D b
int64 in_count          # from its right side to its left, looking from a to b: upwards over a line
                        # drawn from left to right
int64 out_count         # from its left side to its right
LineClassCount[] classes  # the same by class; they add up to the counts above
