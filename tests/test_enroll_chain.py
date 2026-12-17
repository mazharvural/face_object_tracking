import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from enroll_chain import next_chain_box  # noqa: E402

PHONE = (100, 100, 140, 180)


class NextChainBoxTest(unittest.TestCase):
  def test_moved_box_continues(self):
    self.assertEqual(next_chain_box(PHONE, [(106, 102, 146, 182)]), (106, 102, 146, 182))

  def test_turned_phone_continues(self):  # upright -> sideways, same centre
    self.assertEqual(next_chain_box(PHONE, [(80, 120, 160, 160)]), (80, 120, 160, 160))

  def test_laptop_under_phone_does_not_continue(self):
    self.assertIsNone(next_chain_box(PHONE, [(0, 60, 400, 300)]))

  def test_best_overlap_wins(self):
    near, far = (102, 100, 142, 180), (115, 100, 155, 180)  # IoU ~0.90 vs ~0.45
    self.assertEqual(next_chain_box(PHONE, [far, near]), near)

  def test_two_close_candidates_is_none(self):  # phone and remote both overlap the old box
    self.assertIsNone(next_chain_box(PHONE, [(104, 100, 144, 180), (96, 100, 136, 180)]))

  def test_no_boxes(self):
    self.assertIsNone(next_chain_box(PHONE, []))


if __name__ == "__main__":
  unittest.main()
