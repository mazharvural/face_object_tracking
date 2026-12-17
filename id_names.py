"""Labels keyed by track id, re-checked every `recheck` seconds.

An id is due at once (and must be named with the full threshold, see `strict`) when its YOLO class
changed or when it comes back from coasting: the tracker may have moved it to another object.
"""


class IdNames:
  def __init__(self, recheck=1.0):
    self.recheck = recheck
    self.data = {}      # id -> (label, score, checked_at, cls)
    self.coasting = set()  # ids last seen as predicted boxes
    self.reset = set()  # ids that must be named again from scratch (no hysteresis)

  def due(self, ids, now, classes=None):
    """Ids that need a vector now. classes (parallel to ids) are their current YOLO names."""
    out = []
    for k, i in enumerate(ids):
      d = self.data.get(i)
      if d is not None and classes is not None and d[3] is not None and classes[k] != d[3]:
        self.reset.add(i)
      if i in self.coasting and d is not None:
        self.reset.add(i)
      self.coasting.discard(i)
      if d is None or i in self.reset or now - d[2] >= self.recheck:
        out.append(i)
    return out

  def mark_coasting(self, ids):
    """These ids are predicted (coasting) boxes this frame."""
    self.coasting.update(ids)

  def strict(self, id):
    """True if the id's next label must use the full threshold (class changed or back from coasting)."""
    return id in self.reset

  def set(self, id, label, score, now, cls=None):
    old = self.data.get(id)
    if cls is None and old is not None:
      cls = old[3]
    self.data[id] = (label, score, now, cls)
    self.reset.discard(id)

  def get(self, id):
    d = self.data.get(id)
    return None if d is None else (d[0], d[1])

  def keep_only(self, ids):
    keep = set(ids)
    self.data = {i: d for i, d in self.data.items() if i in keep}
    self.coasting &= keep
    self.reset &= keep

  def clear(self):
    self.data = {}
    self.coasting = set()
    self.reset = set()
