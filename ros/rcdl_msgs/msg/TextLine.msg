# One line of text found in a frame, and what it says.

float32[8] corners  # the line's quadrilateral in the frame's pixels: x, y of top-left, top-right,
                    # bottom-right, bottom-left (the reading direction runs from the first to the second)
string text
float32 score       # the recognizer's confidence in [0, 1]
float32 box_score   # the detector's
