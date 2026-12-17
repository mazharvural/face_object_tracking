"""Continue an enrolled object's box from one YOLO message to the next.

While an object is being enrolled, its box must keep following the same object. If two boxes
match the old one about equally well (a phone and a remote lying on the same spot), the chain
stops instead of guessing: switching to the wrong object is worse than losing the track.
"""
from box_match import iou, same_object

AMBIGUOUS = 0.1  # IoU gap under which the best and second candidate count as a tie


def next_chain_box(prev, boxes):
  """The box in boxes that continues prev, or None when none fits or the choice is ambiguous."""
  cands = sorted(((iou(prev, b), tuple(b)) for b in boxes if same_object(prev, b)), reverse=True)
  if not cands:
    return None
  if len(cands) > 1 and cands[0][0] - cands[1][0] <= AMBIGUOUS:
    return None
  return cands[0][1]
