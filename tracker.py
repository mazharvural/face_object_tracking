"""A small ByteTrack-style tracker: stable ids per box, and a Kalman prediction while YOLO misses.

Pure numpy, no Qt. State per track is (cx, cy, w, h, vx, vy, vw, vh), constant velocity, px and px/s.
All tracks are predicted to the same time, so F and Q are built once per update and the Kalman
steps run on stacked arrays.
"""
import numpy as np

SIGMA_POS = 1800.0  # px/s^2 position process noise: a phone waved at ~300 px/s (1 s sine) keeps its id
SIGMA_SIZE = 100.0  # px/s^2 size process noise: box size changes slowly, so w/h do not chase jitter
SIGMA_R = 2.0       # px measurement noise: smooths YOLO box jitter a little
TENTATIVE_COAST = 0.1  # s a one-frame track may coast: bridges a single missed frame, CONF 0.10 flicker dies fast
VEL_VAR = 1e5       # big start variance on velocity: the second match already gives a useful speed
_SIGMA = np.array([SIGMA_POS, SIGMA_POS, SIGMA_SIZE, SIGMA_SIZE])


def _to_state(box):
  x1, y1, x2, y2 = box
  return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0, 0, 0, 0], float)


def _box(x):
  return (x[0] - x[2] / 2, x[1] - x[3] / 2, x[0] + x[2] / 2, x[1] + x[3] / 2)


def _corners(X):
  """(n, 8) states -> (n, 4) boxes x1, y1, x2, y2."""
  half = X[:, 2:4] / 2
  return np.hstack([X[:, :2] - half, X[:, :2] + half])


def _iou_matrix(a, b):
  """IoU of every box in a (n, 4) with every box in b (m, 4), shape (n, m)."""
  ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
  iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
  inter = ix * iy
  area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
  area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
  union = area_a[:, None] + area_b[None, :] - inter
  return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def _motion(dt):
  """F and Q for one time step dt (white-noise acceleration on each (position, velocity) pair)."""
  F = np.eye(8)
  F[:4, 4:] = np.eye(4) * dt
  s2 = _SIGMA ** 2
  Q = np.zeros((8, 8))
  idx = np.arange(4)
  Q[idx, idx] = s2 * dt ** 4 / 4
  Q[idx, idx + 4] = Q[idx + 4, idx] = s2 * dt ** 3 / 2
  Q[idx + 4, idx + 4] = s2 * dt ** 2
  return F, Q


class _Track:
  def __init__(self, tid, box, cls, name, conf, now):
    self.id, self.cls, self.name, self.conf = tid, cls, name, conf
    self.x = _to_state(box)
    self.P = np.diag([SIGMA_R ** 2] * 4 + [VEL_VAR] * 4)
    self.t = self.matched = now
    self.hits = 1   # a one-frame track (usually CONF 0.10 flicker) coasts only TENTATIVE_COAST


def _greedy(M, rows, cols, iou_min):
  """Pairs (row, col) from the IoU matrix M restricted to rows x cols, best IoU first, each used once."""
  if not rows or not cols:
    return []
  sub = M[np.ix_(rows, cols)]
  cand = np.argwhere(sub >= iou_min)
  if not len(cand):
    return []
  order = np.argsort(-sub[cand[:, 0], cand[:, 1]], kind="stable")
  out, used_b, used_t = [], set(), set()
  for r, c in cand[order]:
    i, j = rows[r], cols[c]
    if i not in used_b and j not in used_t:
      out.append((i, j))
      used_b.add(i)
      used_t.add(j)
  return out


class Tracker:
  def __init__(self, width, height, start_id=1, max_coast=0.5, high_conf=0.25, iou_high=0.3, iou_low=0.5,
               ignore=frozenset()):
    """ignore: YOLO names (person, car, ...) that never share a track with other names, so a hand
    over a phone cannot take the phone's id."""
    self.width, self.height, self.next_id = width, height, start_id
    self.max_coast, self.high_conf, self.iou_high, self.iou_low = max_coast, high_conf, iou_high, iou_low
    self.ignore = frozenset(ignore)
    self.tracks = []

  def _predict(self, now):
    if not self.tracks:
      return
    dt = max(now - self.tracks[0].t, 0.0)   # every track was last moved to the same time
    F, Q = _motion(dt)
    X = np.array([t.x for t in self.tracks]) @ F.T
    P = F @ np.array([t.P for t in self.tracks]) @ F.T + Q
    X[:, 2:4] = np.maximum(X[:, 2:4], 1.0)
    for k, t in enumerate(self.tracks):
      t.x, t.P, t.t = X[k], P[k], now

  @staticmethod
  def _correct(tracks, boxes):
    """Batched Kalman update of tracks with their measured boxes (H picks cx, cy, w, h)."""
    X = np.array([t.x for t in tracks])
    P = np.array([t.P for t in tracks])
    Z = np.array([_to_state(b)[:4] for b in boxes])
    S = P[:, :4, :4] + np.eye(4) * SIGMA_R ** 2
    K = P[:, :, :4] @ np.linalg.inv(S)                    # (n, 8, 4)
    X = X + (K @ (Z - X[:, :4])[:, :, None])[:, :, 0]
    P = P - K @ P[:, :4, :]
    X[:, 2:4] = np.maximum(X[:, 2:4], 1.0)
    for k, t in enumerate(tracks):
      t.x, t.P = X[k], P[k]

  def update(self, boxes, confs, classes, names, now):
    old_size = [t.x[2:4].copy() for t in self.tracks]
    self._predict(now)
    n = len(boxes)
    match = {}   # box index -> track
    if n and self.tracks:
      M = _iou_matrix(np.asarray(boxes, float).reshape(-1, 4), _corners(np.array([t.x for t in self.tracks])))
      box_ign = np.array([nm in self.ignore for nm in names])
      trk_ign = np.array([t.name in self.ignore for t in self.tracks])
      M[box_ign[:, None] != trk_ign[None, :]] = -1.0   # never across the IGNORE boundary
      strong = [i for i in range(n) if confs[i] >= self.high_conf]
      weak = [i for i in range(n) if confs[i] < self.high_conf]
      pairs = _greedy(M, strong, list(range(len(self.tracks))), self.iou_high)
      used = {j for _, j in pairs}
      pairs += _greedy(M, weak, [j for j in range(len(self.tracks)) if j not in used], self.iou_low)
      for i, j in pairs:
        match[i] = self.tracks[j]
      if pairs:
        self._correct([self.tracks[j] for _, j in pairs], [boxes[i] for i, _ in pairs])
      for i, j in pairs:
        self.tracks[j].cls, self.tracks[j].name, self.tracks[j].conf = classes[i], names[i], confs[i]
        self.tracks[j].matched = now
        self.tracks[j].hits += 1
    matched = {id(t) for t in match.values()}
    for t, size in zip(self.tracks, old_size):   # a coasting box moves but does not grow or shrink
      if id(t) not in matched:
        t.x[2:4] = size
        t.x[6:8] = 0.0
    for i, b in enumerate(boxes):   # unmatched boxes open tracks
      if i not in match:
        match[i] = _Track(self.next_id, b, classes[i], names[i], confs[i], now)
        self.next_id += 1
        self.tracks.append(match[i])
        matched.add(id(match[i]))
    self.tracks = [t for t in self.tracks if id(t) in matched or self._alive(t, now)]
    out = [self._out(match[i], False) for i in range(n)]
    return out + [self._out(t, True) for t in self.tracks if id(t) not in matched]

  def _alive(self, t, now):
    x1, y1, x2, y2 = _box(t.x)
    inside = x2 > 0 and x1 < self.width and y2 > 0 and y1 < self.height
    coast = self.max_coast if t.hits >= 2 else min(self.max_coast, TENTATIVE_COAST)
    return now - t.matched <= coast and inside

  @staticmethod
  def _out(t, predicted):
    return {"id": t.id, "box": _box(t.x), "cls": t.cls, "name": t.name,
            "conf": 0.0 if predicted else t.conf, "predicted": predicted}


def message_fields(tracks):
  return {"boxes": [[round(float(v), 1) for v in t["box"]] for t in tracks],
          "classes": [t["cls"] for t in tracks], "names": [t["name"] for t in tracks],
          "confs": [round(t["conf"], 3) for t in tracks], "ids": [t["id"] for t in tracks],
          "predicted": [t["predicted"] for t in tracks]}
