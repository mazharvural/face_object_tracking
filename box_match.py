"""Small box helpers shared by the GUI and object_vectors (box overlap, click picking, scaling).
Pure functions, no Qt, so they are easy to test.
"""


def scale_box(box, sx, sy):
  """(x1, y1, x2, y2) scaled from one frame size to another."""
  x1, y1, x2, y2 = box
  return (x1 * sx, y1 * sy, x2 * sx, y2 * sy)


def iou(a, b):
  ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
  iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
  inter = ix * iy
  union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / union if union > 0 else 0.0


def _centre_inside(a, b):
  cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
  return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def same_object(a, b):
  """Good overlap, or each centre inside the other box (a fast camera move lowers the IoU).
  Both centres are required so a small object on a big one (phone on a laptop) does not match it."""
  return iou(a, b) > 0.3 or (_centre_inside(a, b) and _centre_inside(b, a))


def match_boxes(objs, yolo):
  """For each box in objs, the index of its YOLO box or None. Best overlaps are paired first and
  every box is used at most once, so two neighbouring objects do not swap names."""
  pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(objs) for j, b in enumerate(yolo)
                  if same_object(a, b)), reverse=True)
  result, used = [None] * len(objs), set()
  for _, i, j in pairs:
    if result[i] is None and j not in used:
      result[i] = j
      used.add(j)
  return result


def pick_candidate(point, boxes):
  """Index of the smallest box containing point (x, y), or None. Smallest wins so a click on a
  phone lying on a laptop picks the phone."""
  x, y = point
  hits = [(((b[2] - b[0]) * (b[3] - b[1])), i) for i, b in enumerate(boxes)
          if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
  return min(hits)[1] if hits else None
