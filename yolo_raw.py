"""Pure helpers for running YOLOE NCNN models without ultralytics.

Model contract (yoloe-26n-home_ncnn_model):
  - input blob "in0": 3 x 160 x 160, RGB, values 0-1 (letterboxed, pad 114/255).
  - output blob "410": [96, 525]. Rows 0-3 are cx, cy, w, h, already decoded,
    in 160x160 input pixels. Rows 4-95 are sigmoid class scores (92 classes).
    (Do not use "out0": it also carries mask coefficients we do not need.)

Imports only numpy, cv2 and yaml so it can be unit-tested without ncnn.
"""
import os

import cv2
import numpy as np
import yaml


def letterbox(bgr, size=160):
  """BGR HxWxsize frame (H <= size) -> (float32 3 x size x size RGB 0-1, pad_y)."""
  h = bgr.shape[0]
  pad_y = (size - h) // 2
  canvas = np.full((size, size, 3), 114, np.uint8)
  canvas[pad_y:pad_y + h] = bgr
  chw = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
  return np.ascontiguousarray(chw), pad_y


def decode(raw, conf, pad_y, frame_w, frame_h, iou=0.7):
  """Raw (4 + nc, N) output -> (boxes xyxy (K, 4), confs (K,), cls (K,)).

  Boxes are in frame pixels, clipped. Class-agnostic NMS runs first in
  letterbox space (as in ultralytics), then boxes are unpadded and clipped; sorted by
  confidence descending.
  """
  if raw.ndim != 2 or raw.shape[0] < 5:
    raise ValueError(f"expected raw shape (4 + nc, N), got {raw.shape}")
  scores = raw[4:]
  cls = scores.argmax(axis=0)
  best = scores.max(axis=0)
  keep = best >= conf
  if not keep.any():
    return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), np.int64)
  box = raw[:4, keep].T.astype(np.float64)
  best = best[keep].astype(np.float64)
  cls = cls[keep].astype(np.int64)
  # NMS in letterbox space (like ultralytics), then unpad + clip
  x1 = box[:, 0] - box[:, 2] / 2
  x2 = box[:, 0] + box[:, 2] / 2
  y1 = box[:, 1] - box[:, 3] / 2
  y2 = box[:, 1] + box[:, 3] / 2
  xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
  idx = cv2.dnn.NMSBoxes(xywh.tolist(), best.tolist(), conf, iou)
  idx = np.asarray(idx, dtype=np.int64).reshape(-1)
  idx = idx[np.argsort(-best[idx], kind="stable")]
  xyxy = np.stack([
    np.clip(x1[idx], 0, frame_w),
    np.clip(y1[idx] - pad_y, 0, frame_h),
    np.clip(x2[idx], 0, frame_w),
    np.clip(y2[idx] - pad_y, 0, frame_h),
  ], axis=1)
  return xyxy, best[idx], cls[idx]


def load_names(model_dir):
  """Class id -> name map from <model_dir>/metadata.yaml."""
  with open(os.path.join(model_dir, "metadata.yaml")) as f:
    data = yaml.safe_load(f)
  return {int(k): v for k, v in data["names"].items()}
