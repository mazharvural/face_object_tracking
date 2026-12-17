import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from yolo_raw import decode, letterbox, load_names  # noqa: E402


def make_raw(nc=92, n=525):
  return np.zeros((4 + nc, n), np.float32)


class YoloRawTest(unittest.TestCase):
  def test_letterbox_shape_pad_rgb(self):
    bgr = np.zeros((120, 160, 3), np.uint8)
    bgr[..., 0] = 255  # pure blue
    chw, pad = letterbox(bgr)
    self.assertEqual(chw.shape, (3, 160, 160))
    self.assertEqual(chw.dtype, np.float32)
    self.assertTrue(chw.flags.c_contiguous)
    self.assertEqual(pad, 20)
    self.assertTrue(np.allclose(chw[:, :20], 114 / 255))
    self.assertTrue(np.allclose(chw[:, 140:], 114 / 255))
    self.assertTrue(np.allclose(chw[2, 20:140], 1.0))  # B -> channel 2
    self.assertTrue(np.allclose(chw[0, 20:140], 0.0))

  def test_decode_empty(self):
    b, c, k = decode(make_raw(), 0.10, 20, 160, 120)
    self.assertEqual(b.shape, (0, 4))
    self.assertEqual(c.shape, (0,))
    self.assertEqual(k.shape, (0,))

  def test_decode_unpads_and_clips(self):
    raw = make_raw()
    raw[:4, 0] = [80, 30, 40, 20]  # cx, cy, w, h
    raw[4 + 7, 0] = 0.9
    raw[:4, 1] = [150, 25, 40, 20]  # sticks out right/top
    raw[4 + 3, 1] = 0.5
    b, c, k = decode(raw, 0.10, 20, 160, 120)
    self.assertTrue(np.allclose(b[0], [60, 0, 100, 20]))
    self.assertEqual(k[0], 7)
    self.assertTrue(np.isclose(c[0], 0.9))
    self.assertTrue(np.allclose(b[1], [130, 0, 160, 15]))
    self.assertEqual(k[1], 3)

  def test_decode_agnostic_nms(self):
    raw = make_raw()
    raw[:4, 0] = [80, 80, 40, 40]
    raw[4 + 43, 0] = 0.8  # "cup"
    raw[:4, 1] = [81, 80, 40, 40]
    raw[4 + 44, 1] = 0.6  # "mug", same object
    b, c, k = decode(raw, 0.10, 20, 160, 120)
    self.assertEqual(len(b), 1)
    self.assertEqual(k[0], 43)

  def test_decode_nms_before_clip(self):
    # Letterbox space, pad_y = 20. A: y 0..30, B: y -4..26, both x 60..100.
    # Unclipped IoU = inter 26*40 / (1200 + 1200 - 1040) = 1040/1360 = 0.765 >= 0.7
    # -> ultralytics (NMS before unpad/clip) keeps only the higher score.
    # Clipped in frame space: A y 0..10, B y 0..6 -> IoU 6/10 = 0.6 < 0.7,
    # so clip-before-NMS would wrongly keep both.
    raw = make_raw()
    raw[:4, 0] = [80, 15, 40, 30]
    raw[4 + 5, 0] = 0.9
    raw[:4, 1] = [80, 11, 40, 30]
    raw[4 + 6, 1] = 0.6
    b, c, k = decode(raw, 0.10, 20, 160, 120)
    self.assertEqual(len(b), 1)
    self.assertEqual(k[0], 5)
    self.assertTrue(np.allclose(b[0], [60, 0, 100, 10]))

  def test_decode_conf_filter(self):
    raw = make_raw()
    raw[:4, 0] = [80, 80, 40, 40]
    raw[4, 0] = 0.09
    self.assertEqual(len(decode(raw, 0.10, 20, 160, 120)[0]), 0)

  def test_decode_rejects_wrong_shape(self):
    with self.assertRaises(ValueError):
      decode(np.zeros((96,)), 0.1, 20, 160, 120)
    with self.assertRaises(ValueError):
      decode(np.zeros((4, 525)), 0.1, 20, 160, 120)

  def test_load_names_real_model(self):
    names = load_names(os.path.join(ROOT, "yoloe-26n-home_ncnn_model"))
    self.assertEqual(len(names), 92)
    self.assertEqual(names[0], "thing")
    self.assertEqual(names[91], "bus")


if __name__ == "__main__":
  unittest.main()
