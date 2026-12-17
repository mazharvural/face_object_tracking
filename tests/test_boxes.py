from boxes import GREEN, RED, YELLOW, face_boxes

YOLO = {"width": 160, "height": 120, "boxes": [[16, 12, 32, 24]]}


def face(label, score, box):
  return {"faces": [{"label": label, "score": score, "box": box}]}


def test_yolo_box_is_scaled_to_the_frame():
  (x1, y1, x2, y2, _, _), = face_boxes(640, 480, YOLO, {})
  assert (x1, y1, x2, y2) == (64, 48, 128, 96)


def test_known_face_is_green_with_name_and_score():
  (*_, text, color), = face_boxes(640, 480, YOLO, face("alice", 0.81, [70, 50, 120, 90]))
  assert text == "alice 0.81" and color == GREEN


def test_unknown_face_is_red():
  (*_, text, color), = face_boxes(640, 480, YOLO, face("Unknown", 0.40, [70, 50, 120, 90]))
  assert text == "Unknown 0.40" and color == RED


def test_face_outside_the_box_leaves_it_yellow():
  (*_, text, color), = face_boxes(640, 480, YOLO, face("alice", 0.81, [400, 300, 450, 350]))
  assert text == "..." and color == YELLOW


def test_silent_yolo_draws_nothing():
  assert face_boxes(640, 480, None, face("alice", 0.81, [70, 50, 120, 90])) == []
