"""Which boxes to draw on a video frame: pure functions, no widgets, so they are easy to test.

A box is (x1, y1, x2, y2, text, color) in pixels of the decoded video frame.
"""
from PySide6.QtGui import QColor

YELLOW = QColor(255, 255, 0)   # face found, not recognized yet
RED = QColor(255, 0, 0)        # Unknown
GREEN = QColor(0, 200, 0)      # a registered person or object
CYAN = QColor(0, 220, 220)     # object being enrolled
ORANGE = QColor(255, 150, 0)   # object candidates while selecting


def label_for(box, faces):
  """The face whose center lies inside the box: (label, score), or ("...", None) if none does."""
  x1, y1, x2, y2 = box
  for f in faces:
    fx = (f["box"][0] + f["box"][2]) / 2
    fy = (f["box"][1] + f["box"][3]) / 2
    if x1 <= fx <= x2 and y1 <= fy <= y2:
      return f["label"], f["score"]
  return "...", None


def face_boxes(w, h, yolo, face_result):
  """YOLO face boxes scaled from YOLO's small frame to the w x h video, each with its name.
  yolo is None when YOLO is silent or too old: then nothing is drawn."""
  if yolo is None:
    return []
  sx, sy = w / yolo["width"], h / yolo["height"]
  faces = face_result.get("faces", [])
  boxes = []
  for a, b, c, d in yolo["boxes"]:
    box = (int(a * sx), int(b * sy), int(c * sx), int(d * sy))
    label, score = label_for(box, faces)
    if score is None:
      boxes.append((*box, label, YELLOW))
    else:
      boxes.append((*box, f"{label} {score:.2f}", RED if label == "Unknown" else GREEN))
  return boxes
