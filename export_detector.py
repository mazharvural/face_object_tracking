"""Builds a narrowed YOLOE detector (run on the PC).

yoloe-26n-seg-pf.pt knows 4585 classes but computes all of them every frame, so it is very slow (~290 ms on the PC).
This script keeps only the words in WORDS in the class layer (~90 classes -> ~55 ms on the PC).
General words (thing, tool, gadget, container, toy...) are in the list, so objects that are not listed
are usually found as one of them. If an object is never found, add a fitting word to WORDS and run again.
The script tells you whether a word is in YOLOE's vocabulary.

  python3 export_detector.py
Output: yoloe-26n-home.pt and yoloe-26n-home_ncnn_model/ (send this folder to the Pi)
"""
import os

import torch
from ultralytics import YOLOE

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = "yoloe-26n-seg-pf.pt"
OUT = "yoloe-26n-home.pt"
IMGSZ = 160

WORDS = [
  # general
  "thing", "tool", "gadget", "container", "toy", "box", "package", "accessory", "ornament", "figurine",
  "sculpture", "puzzle",
  # electronics
  "phone", "smartphone", "tablet", "tablet computer", "laptop", "keyboard", "mouse", "remote", "camera",
  "earphone", "charger", "cable", "plug", "battery", "calculator", "game controller", "joystick", "clock", "watch",
  "lamp",
  # desk / stationery
  "pen", "pencil", "book", "notebook", "paper", "envelope", "card", "stationery", "tape", "stapler", "scissors",
  # kitchen
  "cup", "mug", "bottle", "bottle cap", "lid", "can", "jar", "bowl", "plate", "spoon", "fork", "knife",
  "utensil", "kitchen utensil", "tableware",
  # personal
  "key", "glasses", "sunglasses", "bag", "backpack", "handbag", "shoe", "hat", "cap", "umbrella", "ring",
  "bracelet", "necklace", "tie", "coin", "toothbrush", "comb", "lipstick", "perfume", "personal care",
  "medicine", "tissue",
  # tools
  "screwdriver", "hammer", "wrench",
  # other
  "ball", "doll", "candle", "vase", "plant", "flower",
  # not for enrollment: so person / vehicle boxes are not mixed up with objects
  "person", "car", "bus",
]


def main():
  os.chdir(HERE)
  model = YOLOE(SOURCE)
  inv = {v: k for k, v in model.names.items()}
  words = list(dict.fromkeys(WORDS))
  missing = [w for w in words if w not in inv]
  if missing:
    print("Not in YOLOE vocabulary, skipped:", missing)
  words = [w for w in words if w in inv]
  idx = torch.tensor([inv[w] for w in words])

  head = model.model.model[-1]
  for name in ("lrpc", "one2one_lrpc"):
    for lrpc in getattr(head, name, []):
      old = lrpc.vocab
      if isinstance(old, torch.nn.Linear):
        new = torch.nn.Linear(old.in_features, len(words))
      else:
        new = torch.nn.Conv2d(old.in_channels, len(words), 1)
      with torch.no_grad():
        new.weight.copy_(old.weight[idx])
        new.bias.copy_(old.bias[idx])
      lrpc.vocab = new
  head.nc = len(words)
  head.no = head.nc + head.reg_max * 4
  model.model.names = dict(enumerate(words))
  model.save(OUT)

  YOLOE(OUT).export(format="ncnn", imgsz=IMGSZ)
  print(f"{len(words)} classes -> {OUT[:-3]}_ncnn_model/")


if __name__ == "__main__":
  main()
