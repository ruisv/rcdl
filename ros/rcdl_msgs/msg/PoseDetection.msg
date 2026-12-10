# One body found in a frame: its box and its joints (COCO's 17 for a YOLO pose model:
# nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles; left before right).
# A face from face_detector: its box and five landmarks (the eyes, the nose, the corners of
# the mouth, each on the viewer's left first).

vision_msgs/Detection2D detection
Keypoint2D[] keypoints
