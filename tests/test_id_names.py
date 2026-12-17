import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from id_names import IdNames  # noqa: E402


class IdNamesTest(unittest.TestCase):
  def setUp(self):
    self.n = IdNames(recheck=1.0)

  def test_new_id_is_due(self):
    self.assertEqual(self.n.due([7, 8], 0.0), [7, 8])

  def test_checked_id_waits_for_recheck(self):
    self.n.set(7, "phone", 0.8, 0.0)
    self.assertEqual(self.n.due([7], 0.5), [])
    self.assertEqual(self.n.due([7], 1.0), [7])
    self.assertEqual(self.n.get(7), ("phone", 0.8))

  def test_keep_only_forgets_gone_ids(self):
    self.n.set(7, "phone", 0.8, 0.0)
    self.n.keep_only([8])
    self.assertIsNone(self.n.get(7))

  def test_clear(self):
    self.n.set(7, "phone", 0.8, 0.0)
    self.n.clear()
    self.assertEqual(self.n.due([7], 0.1), [7])

  def test_class_change_makes_id_due(self):
    self.n.set(7, "phone", 0.8, 0.0, "cell phone")
    self.assertEqual(self.n.due([7], 0.1, ["cell phone"]), [])
    self.assertEqual(self.n.due([7], 0.2, ["cup"]), [7])
    self.assertTrue(self.n.strict(7))
    self.n.set(7, "mug", 0.9, 0.2, "cup")
    self.assertFalse(self.n.strict(7))
    self.assertEqual(self.n.due([7], 0.3, ["cup"]), [])

  def test_back_from_coasting_is_due(self):
    self.n.set(7, "phone", 0.8, 0.0, "cell phone")
    self.n.mark_coasting([7])
    self.assertEqual(self.n.due([7], 0.2, ["cell phone"]), [7])
    self.assertTrue(self.n.strict(7))

  def test_set_without_class_keeps_class(self):
    self.n.set(7, "phone", 0.8, 0.0, "cell phone")
    self.n.set(7, "phone", 0.9, 0.5)
    self.assertEqual(self.n.due([7], 0.6, ["cup"]), [7])


if __name__ == "__main__":
  unittest.main()
