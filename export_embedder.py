"""Exports the object embedding model from yolov8n-cls.pt to NCNN (run once on the PC).

The classification layer (Linear 1280->1000) is removed; the pooled 1280-d vector is kept.
Output: yolov8n_cls_embed_ncnn/model.ncnn.param + model.ncnn.bin  (input "in0", output "out0")
Input: 1x3x224x224, RGB, 0-1 (no mean/std normalization).

  python3 export_embedder.py
"""
import os
import shutil

import pnnx
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "yolov8n_cls_embed_ncnn")


class ClsEmbed(torch.nn.Module):
  def __init__(self, m):
    super().__init__()
    self.body = torch.nn.Sequential(*m.model[:-1])
    head = m.model[-1]
    self.conv, self.pool = head.conv, head.pool

  def forward(self, x):
    return self.pool(self.conv(self.body(x))).flatten(1)


net = ClsEmbed(YOLO(os.path.join(HERE, "yolov8n-cls.pt")).model.float()).eval()
os.makedirs(OUT, exist_ok=True)
with torch.no_grad():
  pnnx.export(net, os.path.join(OUT, "model.pt"), (torch.rand(1, 3, 224, 224),))

# Keep only the NCNN files
for f in os.listdir(OUT):
  if not f.startswith("model.ncnn."):
    p = os.path.join(OUT, f)
    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
print("Saved:", sorted(os.listdir(OUT)))
