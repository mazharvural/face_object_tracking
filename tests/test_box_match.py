import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from box_match import match_boxes, pick_candidate, scale_box  # noqa: E402


class MatchBoxesTest(unittest.TestCase):
  def test_moved_object_matches(self):
    self.assertEqual(match_boxes([(10, 10, 50, 50)], [(14, 12, 54, 52)]), [0])

  def test_no_overlap_is_none(self):
    self.assertEqual(match_boxes([(10, 10, 50, 50)], [(100, 100, 140, 140)]), [None])

  def test_empty_inputs(self):
    self.assertEqual(match_boxes([], [(0, 0, 5, 5)]), [])
    self.assertEqual(match_boxes([(0, 0, 5, 5)], []), [None])

  def test_neighbours_do_not_swap(self):
    objs = [(0, 0, 40, 40), (30, 0, 70, 40)]   # two cups, overlapping a little
    yolo = [(32, 0, 72, 40), (2, 0, 42, 40)]   # YOLO lists them in the other order
    self.assertEqual(match_boxes(objs, yolo), [1, 0])

  def test_each_yolo_box_used_once(self):
    objs = [(0, 0, 40, 40), (2, 2, 42, 42)]
    self.assertEqual(sorted(match_boxes(objs, [(1, 1, 41, 41)]), key=str), [0, None])

  def test_small_object_does_not_snap_to_big_box(self):
    phone, laptop = (100, 80, 120, 100), (0, 0, 160, 120)  # laptop centre (80, 60) is outside the phone
    self.assertEqual(match_boxes([phone], [laptop]), [None])

  def test_shifted_small_object_matches_by_centres(self):
    # IoU below 0.3 after a fast camera move, but each centre is inside the other box
    self.assertEqual(match_boxes([(10, 10, 30, 30)], [(18, 18, 38, 38)]), [0])


class PickCandidateTest(unittest.TestCase):
  def test_phone_on_laptop_picks_phone(self):
    self.assertEqual(pick_candidate((120, 140), [(0, 60, 400, 300), (100, 100, 140, 180)]), 1)

  def test_outside_all_is_none(self):
    self.assertIsNone(pick_candidate((500, 10), [(0, 0, 40, 40)]))

  def test_empty(self):
    self.assertIsNone(pick_candidate((1, 1), []))


class ScaleBoxTest(unittest.TestCase):
  def test_scales_each_axis(self):
    self.assertEqual(scale_box((10, 20, 30, 40), 4, 2), (40, 40, 120, 80))


if __name__ == "__main__":
  unittest.main()
