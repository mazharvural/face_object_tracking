import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tracker import Tracker, message_fields  # noqa: E402

T = 1 / 30


def run(tr, frames):  # frames: list of (t, boxes, confs)
  out = None
  for t, boxes, confs in frames:
    out = tr.update(boxes, confs, [0] * len(boxes), ["cell phone"] * len(boxes), t)
  return out


def moving(n, dx=3, t0=0.0):
  return [(t0 + i * T, [(10 + i * dx, 10, 30 + i * dx, 30)], [0.9]) for i in range(n)]


class TrackerTest(unittest.TestCase):
  def setUp(self):
    self.tr = Tracker(160, 120)

  def test_moving_box_keeps_id(self):
    out = run(self.tr, moving(6))
    self.assertEqual([(o["id"], o["predicted"]) for o in out], [(1, False)])

  def test_start_id(self):
    out = Tracker(160, 120, start_id=5000).update([(0, 0, 10, 10)], [0.9], [0], ["cup"], 0.0)
    self.assertEqual(out[0]["id"], 5000)

  def test_short_miss_coasts_forward(self):
    last = run(self.tr, moving(6))[0]["box"]
    out = self.tr.update([], [], [], [], 5 * T + 0.2)
    self.assertEqual(len(out), 1)
    self.assertTrue(out[0]["predicted"])
    self.assertEqual(out[0]["id"], 1)
    self.assertGreater(out[0]["box"][0], last[0])   # keeps moving right
    self.assertEqual(out[0]["conf"], 0.0)

  def test_long_miss_drops(self):
    run(self.tr, moving(6))
    self.tr.update([], [], [], [], 5 * T + 0.3)
    self.assertEqual(self.tr.update([], [], [], [], 5 * T + 0.6), [])

  def test_leaving_frame_drops(self):
    run(self.tr, [(i * T, [(120 + 10 * i, 10, 140 + 10 * i, 30)], [0.9]) for i in range(3)])
    out = []
    for k in range(1, 10):                          # coasts right, out of the 160 px frame
      out = self.tr.update([], [], [], [], 2 * T + k * T)
    self.assertEqual(out, [])

  def test_weak_box_keeps_track(self):
    run(self.tr, moving(3))
    out = self.tr.update([(19, 10, 39, 30)], [0.15], [0], ["cell phone"], 3 * T)
    self.assertEqual([(o["id"], o["predicted"]) for o in out], [(1, False)])

  def test_new_object_gets_new_id(self):
    run(self.tr, moving(3))
    out = self.tr.update([(19, 10, 39, 30), (100, 80, 130, 110)], [0.9, 0.9], [0, 0], ["a", "b"], 3 * T)
    self.assertEqual([o["id"] for o in out], [1, 2])

  def test_weak_box_alone_opens_track(self):
    out = self.tr.update([(50, 50, 70, 70)], [0.12], [0], ["remote"], 0.0)
    self.assertEqual([o["id"] for o in out], [1])

  def test_one_frame_flicker_does_not_coast(self):  # CONF 0.10 noise must not pile up ghost tracks
    self.tr.update([(50, 50, 70, 70)], [0.12], [0], ["remote"], 0.0)
    self.assertEqual([o["id"] for o in self.tr.update([], [], [], [], T)], [1])   # one missed frame is bridged
    self.assertEqual([o["id"] for o in self.tr.update([(50, 50, 70, 70)], [0.12], [0], ["remote"], 2 * T)], [1])
    tr = Tracker(160, 120)
    tr.update([(50, 50, 70, 70)], [0.12], [0], ["remote"], 0.0)
    self.assertEqual(tr.update([], [], [], [], 0.15), [])   # never seen twice: gone after TENTATIVE_COAST
    self.assertEqual(tr.tracks, [])

  def test_two_frame_track_coasts(self):
    self.tr.update([(50, 50, 70, 70)], [0.9], [0], ["remote"], 0.0)
    self.tr.update([(51, 50, 71, 70)], [0.9], [0], ["remote"], T)
    out = self.tr.update([], [], [], [], 2 * T)
    self.assertEqual([(o["id"], o["predicted"]) for o in out], [(1, True)])

  def test_neighbours_keep_ids_when_order_swaps(self):
    a, b = (10, 10, 40, 40), (48, 10, 78, 40)
    self.tr.update([a, b], [0.9, 0.9], [0, 0], ["a", "b"], 0.0)
    out = self.tr.update([b, a], [0.9, 0.9], [0, 0], ["b", "a"], T)
    self.assertEqual([(o["name"], o["id"]) for o in out], [("b", 2), ("a", 1)])

  def test_sine_wave_keeps_id(self):  # phone waved +-50 px, 1 s period: ~314 px/s peak
    ids = set()
    for k in range(90):
      t = k * T
      cx = 80 + 50 * math.sin(2 * math.pi * t)
      out = self.tr.update([(cx - 12.5, 40, cx + 12.5, 80)], [0.9], [0], ["cell phone"], t)
      self.assertFalse(any(o["predicted"] for o in out), f"predicted output at frame {k}")
      ids |= {o["id"] for o in out}
    self.assertEqual(ids, {1})

  def test_coasting_box_keeps_size(self):
    jit = [1.5, -1.5, 0.0, 1.5, -1.5, 1.5, 0.0, 1.5, 0.0, -1.5]   # +-1.5 px on every edge
    for k, j in enumerate(jit):
      last = (50 - j, 50 - j, 80 + j, 80 + j)
      self.tr.update([last], [0.9], [0], ["cell phone"], k * T)
    w, h = last[2] - last[0], last[3] - last[1]
    sizes = []
    for k in range(1, 13):   # 0.4 s of misses
      out = self.tr.update([], [], [], [], (9 + k) * T)
      self.assertEqual(len(out), 1)
      b = out[0]["box"]
      sizes.append((b[2] - b[0], b[3] - b[1]))
    for bw, bh in sizes:
      self.assertLess(abs(bw - w) / w, 0.15)
      self.assertLess(abs(bh - h) / h, 0.15)
    self.assertAlmostEqual(sizes[0][0], sizes[-1][0], places=6)   # frozen while coasting
    self.assertAlmostEqual(sizes[0][1], sizes[-1][1], places=6)

  def test_crossing_boxes_keep_ids(self):  # same row, overlap in the middle, then apart
    a_ids, b_ids = set(), set()
    for k in range(40):
      ax, bx = 10 + 3 * k, 130 - 3 * k
      out = self.tr.update([(ax, 50, ax + 20, 70), (bx, 50, bx + 20, 70)], [0.9, 0.9], [0, 0], ["a", "b"], k * T)
      a_ids.add(out[0]["id"])
      b_ids.add(out[1]["id"])
    self.assertEqual((a_ids, b_ids), ({1}, {2}))

  def test_person_does_not_take_phone_id(self):
    tr = Tracker(160, 120, ignore={"person"})
    for k in range(5):
      tr.update([(60, 40, 85, 80)], [0.9], [0], ["cell phone"], k * T)
    out = tr.update([(55, 35, 90, 85)], [0.9], [1], ["person"], 5 * T)   # hand over the phone
    person = [o for o in out if o["name"] == "person"][0]
    self.assertNotEqual(person["id"], 1)
    phone = [o for o in out if o["id"] == 1][0]
    self.assertTrue(phone["predicted"])

  def test_message_fields(self):
    out = self.tr.update([(1.04, 2, 11, 12)], [0.91234], [3], ["cup"], 0.0)
    m = message_fields(out)
    self.assertEqual(m["ids"], [1])
    self.assertEqual(m["predicted"], [False])
    self.assertEqual((m["names"], m["classes"], m["confs"]), (["cup"], [3], [0.912]))
    self.assertEqual(len(m["boxes"][0]), 4)


if __name__ == "__main__":
  unittest.main()
