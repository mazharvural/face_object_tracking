import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from boxes import CYAN, GREEN, ORANGE  # noqa: E402
from object_panel import candidate_boxes, fast_boxes  # noqa: E402

RESULT = {"width": 640, "height": 480, "frame_id": 1,
          "objects": [{"box": [64, 48, 128, 96], "label": "cup", "score": 0.9, "src": "yolo"}],
          "enroll": {}}


def yolo_msg(frame_id, boxes, names=None):
  return {"width": 160, "height": 120, "frame_id": frame_id, "boxes": boxes,
          "names": names or ["cup"] * len(boxes)}


def yolo_ids(frame_id, boxes, ids, predicted=None, names=None):
  return {**yolo_msg(frame_id, boxes, names), "ids": ids, "predicted": predicted or [False] * len(boxes)}


R = {"width": 640, "height": 480, "frame_id": 1, "enroll": {},
     "objects": [{"box": [0, 0, 160, 160], "label": "a", "score": 0.9, "src": "yolo", "id": 11},
                 {"box": [192, 0, 352, 160], "label": "b", "score": 0.9, "src": "yolo", "id": 12}]}


class FastBoxesTest(unittest.TestCase):
  def draw(self, yolo, result=RESULT, w=640, h=480):
    return fast_boxes(w, h, yolo, result)

  def test_no_yolo_is_v3(self):
    self.assertEqual(self.draw(None), [(64, 48, 128, 96, "cup 0.90", GREEN)])

  def test_names_follow_ids_not_positions(self):  # a now stands where b was, and YOLO lists b first
    out = self.draw(yolo_ids(4, [[48, 0, 88, 40], [96, 0, 136, 40]], [11, 12]), R)
    self.assertEqual(out, [(192, 0, 352, 160, "a 0.90", GREEN), (384, 0, 544, 160, "b 0.90", GREEN)])

  def test_predicted_box_is_drawn(self):
    out = self.draw(yolo_ids(4, [[16, 12, 32, 24]], [11], [True]), {**R, "objects": R["objects"][:1]})
    self.assertEqual(out, [(64, 48, 128, 96, "a 0.90", GREEN)])

  def test_named_id_not_drawn_on_ignore_box(self):  # a hand box carrying the phone's id
    out = self.draw(yolo_ids(4, [[16, 12, 32, 24]], [11], names=["person"]), {**R, "objects": R["objects"][:1]})
    self.assertEqual(out, [])

  def test_id_gone_is_not_drawn(self):
    self.assertEqual(self.draw(yolo_ids(4, [[16, 12, 32, 24]], [99]), {**R, "objects": R["objects"][:1]}), [])

  def test_id_without_yolo_is_not_drawn(self):
    self.assertEqual(self.draw(None, {**R, "objects": R["objects"][:1]}), [])

  def test_object_without_id_uses_own_box(self):
    obj = {**R["objects"][0], "id": None}
    self.assertEqual(self.draw(yolo_ids(4, [], []), {**R, "objects": [obj]}),
                     [(0, 0, 160, 160, "a 0.90", GREEN)])

  def test_unknown_is_not_drawn(self):
    unknown = {**RESULT["objects"][0], "box": [300, 200, 400, 300], "label": "Unknown"}
    r = {**RESULT, "objects": [RESULT["objects"][0], unknown]}
    self.assertEqual(self.draw(yolo_msg(1, [[16, 12, 32, 24], [75, 50, 100, 75]]), r),
                     [(64, 48, 128, 96, "cup 0.90", GREEN)])

  def test_target_still_drawn(self):
    r = {**RESULT, "objects": [], "enroll": {"target": [0, 0, 64, 48]}}
    self.assertEqual(self.draw(None, r, 1280, 960), [(0, 0, 128, 96, "target", CYAN)])

  def test_backend_silent_draws_nothing(self):
    self.assertEqual(self.draw(yolo_msg(1, [[1, 1, 9, 9]]), {}), [])



class CandidateBoxesTest(unittest.TestCase):
  def test_scaled_and_filtered(self):
    y = {**yolo_msg(1, [[16, 12, 32, 24], [0, 0, 8, 8], [40, 40, 60, 60]], ["cup", "cup", "person"]),
         "confs": [0.9, 0.1, 0.9]}
    self.assertEqual(candidate_boxes(640, 480, y), [(64.0, 48.0, 128.0, 96.0)])

  def test_missing_confs_kept(self):
    self.assertEqual(len(candidate_boxes(640, 480, yolo_msg(1, [[16, 12, 32, 24]]))), 1)

  def test_no_yolo(self):
    self.assertEqual(candidate_boxes(640, 480, None), [])

  def test_predicted_not_a_candidate(self):
    y = yolo_ids(1, [[16, 12, 32, 24], [40, 40, 60, 60]], [1, 2], [False, True])
    self.assertEqual(candidate_boxes(640, 480, y), [(64.0, 48.0, 128.0, 96.0)])

  def test_candidates_only_while_selecting(self):
    y = yolo_msg(1, [[75, 50, 100, 75]])
    r = {**RESULT, "objects": []}
    self.assertEqual(fast_boxes(640, 480, y, r), [])
    self.assertEqual(fast_boxes(640, 480, y, r, selecting=True),
                     [(300, 200, 400, 300, "", ORANGE)])

  def test_pick_follows_moving_object(self):
    r = {**RESULT, "objects": []}
    out = fast_boxes(640, 480, yolo_msg(2, [[77, 50, 102, 75]]), r,
                     selecting=True, picked=(300, 200, 400, 300))
    self.assertEqual(out, [(308, 200, 408, 300, "selected", ORANGE)])

  def test_pick_without_match_is_drawn_in_place(self):
    r = {**RESULT, "objects": []}
    out = fast_boxes(640, 480, yolo_msg(2, []), r, selecting=True, picked=(300, 200, 400, 300))
    self.assertEqual(out, [(300, 200, 400, 300, "selected", ORANGE)])


if __name__ == "__main__":
  unittest.main()
