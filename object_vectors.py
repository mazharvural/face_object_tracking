"""Object enrollment + recognition (runs on the Orange Pi).

Takes full-resolution frames from camera_capture.py (ipc) and boxes from yolo_objects.py (OBJECT_YOLO_PORT, 9994).
Crops the boxes, turns each crop into a 1280-d vector with yolov8n-cls and compares it with the
registered objects. YOLO's class name is not used; only the name you gave or "Unknown" is shown.

Enrollment (from the GUI, gui/object_panel.py):
  1. Type a name, press "Select object", drag a box around the object on the live video, Enter
  2. The selection is followed through the YOLO boxes (the box that continues the last one);
     an OpenCV tracker (CSRT) is only the fallback while YOLO has no continuing box
  3. Turn the object slowly in your hand or move the camera; samples are taken from the followed box.
     If it drifts to something else (no longer like the selection) it reports "Lost"
     and picks the object up again when it comes back into view.
  4. After SAMPLES samples it is saved as objects/<name>.npz (vectors + small images for searching)

Recognition:
  - YOLO box -> vector -> compare with the registered objects
  - Names follow YOLO track ids (id_names.py); each id is re-checked with a vector about once a second
  - An object found by search mode is followed by a KCF tracker until YOLO sees it again
  - A registered object that has not been seen for a while triggers "search mode": the frame is scanned
    with the small images saved at enrollment and candidates are checked with a vector
    (for objects YOLO never finds)

Commands (OBJECT_COMMAND_PORT, 9991):
  {"cmd": "select", "name": "cup", "crop": "<base64 jpeg>", "box": [x1, y1, x2, y2]}
                                        start enrolling the selected region (adds views if "cup" exists)
  {"cmd": "cancel"}                     stop the running enrollment
  {"cmd": "delete", "name": "cup"}      remove a registered object
  {"cmd": "threshold", "delta": 0.02}   change the recognition threshold
"""
import os

IO_CPUS = {2, 3}  # little cores, next to the camera on 0-1
VEC_CPUS = {3, 6, 7}  # shared with FaceNet: two big cores + spare little core 3
NCNN_THREADS = 1
EMBED_MODEL = "yolov8n_cls_embed_ncnn"


def pin(cpus):
  try:
    os.sched_setaffinity(0, cpus)
  except OSError:
    pass


pin(IO_CPUS)
import zmq

from ports import FULL_IPC, OBJECT_COMMAND_PORT, OBJECT_RESULT_PORT, OBJECT_YOLO_PORT

ctx = zmq.Context()
full_sock = ctx.socket(zmq.SUB)
full_sock.setsockopt(zmq.RCVHWM, 10)
full_sock.setsockopt(zmq.SUBSCRIBE, b"")
full_sock.connect(FULL_IPC)
yolo_sock = ctx.socket(zmq.SUB)
yolo_sock.setsockopt(zmq.CONFLATE, 1)
yolo_sock.setsockopt(zmq.SUBSCRIBE, b"")
yolo_sock.connect(f"tcp://127.0.0.1:{OBJECT_YOLO_PORT}")
out_sock = ctx.socket(zmq.PUB)
out_sock.bind(f"tcp://*:{OBJECT_RESULT_PORT}")
cmd_sock = ctx.socket(zmq.PULL)
cmd_sock.bind(f"tcp://*:{OBJECT_COMMAND_PORT}")

pin(VEC_CPUS)
import base64
import glob
import math
import re
import struct
import threading
import time
from collections import OrderedDict

import cv2
import ncnn
import numpy as np

from box_match import iou, scale_box
from enroll_chain import next_chain_box
from id_names import IdNames

cv2.setNumThreads(1)

HEADER = struct.Struct("<QHH")
FRAME_BUFFER = 30
TRACK_W = 320            # tracking and searching run on a frame shrunk to this width (speed)
TEMPLATE_SIZE = 48       # long side of the small images kept for searching (px)
NAME_MAX_LEN = 32        # gui/object_panel.py uses the same limit
NAME_RE = re.compile(rf"[a-z0-9_-]{{1,{NAME_MAX_LEN}}}")


def clean_name(raw):
  """Turn a user-supplied name into a safe file name, or return "" if it is not usable.

  The command port is reachable from the network and the name becomes objects/<name>.npz,
  so only a-z, 0-9, "_" and "-" are allowed (no "/", "..", etc.).
  """
  if not isinstance(raw, str):
    return ""
  name = raw.strip().lower().replace(" ", "_")
  return name if NAME_RE.fullmatch(name) else ""


def make_tracker(order):
  """Create the first tracker this OpenCV has (older versions keep KCF/CSRT under cv2.legacy)."""
  for name in order:
    for mod in (cv2, getattr(cv2, "legacy", None)):
      f = getattr(mod, f"Tracker{name}_create", None) if mod is not None else None
      if f is not None:
        return name, f()
  raise SystemExit(f"No OpenCV tracker found (tried {order})")


ENROLL_TRACKERS = ("CSRT", "KCF", "MIL")   # CSRT follows size changes (camera moving closer / away)
HOLD_TRACKERS = ("KCF", "MIL", "CSRT")     # KCF is very fast (~6 ms on a PC)


class ObjectRecognitionBackend:
  def __init__(self):
    self.DIR = "objects"
    # A name needs THRESHOLD; once given, it stays at that spot while the score is above KEEP_THRESHOLD
    # (hysteresis: the name doesn't flicker when the score hovers around the threshold).
    # Similarity between different devices was ~0.5-0.67 in tests.
    self.THRESHOLD = 0.75      # changed by the threshold command (KEEP_THRESHOLD moves with it)
    self.KEEP_THRESHOLD = 0.65
    self.SAMPLES = 40          # views per enrollment (each view is saved with 3 different crops)
    self.CROP_MARGINS = (0.0, 0.05, 0.15)  # tight / normal / loose crops at enrollment, so a different YOLO box still matches
    self.MAX_SAMPLES = 1200    # most vectors per name (added + rotated views included; the oldest are dropped when full)
    self.LOG_EVERY = 0         # [scores]/[enroll] log to the terminal every N s: 0 = off, 1.0 for tuning
    self.SAMPLE_GAP = 0.3      # minimum time between two samples (s)
    self.DIVERSITY = 0.97      # skip a sample more similar than this to the last ones (move the camera)
    self.ENROLL_SIM = 0.65     # while enrolling, the tracker box must be at least this similar (else it drifted)
    self.CHAIN_SIM = 0.45      # a chained YOLO box is the same object by continuity; turning it changes its look
    self.CHAIN_DIVERSITY = 0.99  # chained: the object turns in place, so only skip near-identical views
    self.REACQUIRE_SIM = 0.75  # minimum similarity to pick the object up again after losing it
    # Long objects (pen, remote): a view enrolled upright is also saved turned 90 degrees, so the object
    # is recognized lying down too (and the other way round).
    self.ROTATE_VIEWS = True
    # The enrollment tracker keeps the box's width/height ratio, so a pen turned from upright to lying
    # down is cut in the middle. A YOLO box on the same object (vector at least REFIT_SIM) fixes the shape.
    self.REFIT_SIM = 0.70
    self.REFIT_IOU = 0.6       # refit only when the YOLO box differs this much (IoU below) from the tracker box
    self.HOLD_VERIFY = 0.5     # how often (s) a tracked object is re-checked with a vector when YOLO misses it
    self.HOLD_MAX = 3.0        # tracking is dropped after this many s without YOLO or a successful check
    self.SEARCH_AFTER = 0.5    # search mode for a registered object unseen for this many s
    self.SEARCH_PERIOD = 1.0   # how often to search (s)
    self.SEARCH_SCORE = 0.55   # template-matching candidates above this score are checked with a vector
    self.MIN_SIZE = 24         # smallest box side at full resolution (px)
    self.MARGIN = 0.05
    self.MAX_OBJECTS = 6       # vectors only for this many of the largest YOLO boxes per frame (CPU limit)
    # yolo_objects.py sends weak boxes too (CONF 0.10). A box below SHOW_CONF is shown only if it matches a
    # registered object: more of YOUR objects are found, but weak "Unknown" boxes don't clutter the screen.
    self.SHOW_CONF = 0.25
    self.YOLO_WAIT = 0.3       # s without YOLO messages before frames are worked on without boxes
    self.MAX_WEAK = 3          # at most this many new weak boxes get a vector per frame (after the strong ones)
    self.IGNORE = {"person", "car", "bus"}  # no vectors for these, and they are not shown

    self.embedder = ncnn.Net()
    self.embedder.opt.num_threads = NCNN_THREADS
    if self.embedder.load_param(f"{EMBED_MODEL}/model.ncnn.param") or \
       self.embedder.load_model(f"{EMBED_MODEL}/model.ncnn.bin"):
      raise SystemExit(f"Embedding model not found in '{EMBED_MODEL}/' (run export_embedder.py on PC)")
    print("Trackers: enroll =", make_tracker(ENROLL_TRACKERS)[0], "| hold =", make_tracker(HOLD_TRACKERS)[0], flush=True)

    os.makedirs(self.DIR, exist_ok=True)
    self.records = {}
    for p in glob.glob(f"{self.DIR}/*.npz"):
      d = np.load(p, allow_pickle=True)
      self.records[os.path.basename(p)[:-4]] = {
        "vecs": d["vecs"],
        "templates": list(d["templates"]) if "templates" in d else [],
        "sizes": d["sizes"] if "sizes" in d else np.zeros((0, 2)),
      }
    print("Loaded objects:", {k: f"{len(v['vecs'])} samples" for k, v in self.records.items()} or "none", flush=True)
    self.name = ""  # set by the "select" command from the GUI

    self.running = True
    self.lock = threading.Lock()
    self.frames = OrderedDict()
    self.yolo = None             # latest YOLO message
    self.yolo_new = False
    # Requests from the GUI; only the worker thread changes enrollment state and self.records.
    self.select_req = None
    self.cancel_req = False
    self.delete_req = None
    self.enroll_result = ""      # "saved" / "cancelled" after an enrollment ends, for the GUI
    self.out_objects = []
    self.frame_size = (0, 0)
    self.vec_fps = 0.0
    self.msg = ""
    # recognition
    self.id_names = IdNames(recheck=1.0)  # track id -> label
    self.yolo_objects, self.yolo_objects_time = [], 0.0  # labelled objects of the latest YOLO message
    self.scale = 1.0             # small frame width / full frame width (set per frame)
    self.last_log = 0.0
    self.relabel_req = False     # threshold changed: drop cached labels (worker thread does it)
    self.holds = {}              # name -> {"trk", "box", "score", "verified", "seen"}
    self.last_seen = {}          # name -> when it was last seen
    self.last_search = 0.0
    self.search_turn = 0
    # enrollment
    self.enrolling = False
    self.enroll_trk = None
    self.ref = None
    self.samples, self.templates, self.sizes, self.extra_vecs = [], [], [], []
    self.last_sample = 0.0
    self.target = None
    self.lost = False
    self.chained = False       # this frame's box came from the YOLO chain
    self.chain_broken = False  # the chain must pass REACQUIRE_SIM before it is trusted again
    self.last_gate = 0.0       # time of the last REACQUIRE_SIM check on a chain box
    self.last_sim = None       # similarity of the latest sample (for the [enroll] log)
    self.last_gate_sim = None  # similarity of the latest gate check, None if not run
    self.enroll_yolo = ([], 0)  # (full-res YOLO boxes, timestamp) of the latest YOLO message

  # ---------- model ----------
  def embed(self, crops_bgr):
    vecs = []
    for crop in crops_bgr:
      rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB)  # swap channels on the small image
      chw = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()  # keep a reference: ncnn.Mat does not copy
      with self.embedder.create_extractor() as ex:
        ex.input("in0", ncnn.Mat(chw))
        _, out = ex.extract("out0")
        vecs.append(np.array(out).reshape(-1))
    vecs = np.array(vecs)
    return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)

  def crop(self, frame, box, margin=None):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    m = self.MARGIN if margin is None else margin
    mx, my = int((x2 - x1) * m), int((y2 - y1) * m)
    x1, y1, x2, y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    if x2 - x1 < self.MIN_SIZE or y2 - y1 < self.MIN_SIZE:
      return None
    return frame[y1:y2, x1:x2]

  def who(self, vec, sims=None):
    """The closest record above THRESHOLD, else Unknown, and its score. sims: name -> score, if
    already computed for this vector."""
    if sims is None:
      sims = {name: float(np.max(rec["vecs"] @ vec)) for name, rec in self.records.items()}
    best, score = "Unknown", 0.0
    for name, s in sims.items():
      if s > score:
        best, score = name, s
    return (best if score >= self.THRESHOLD else "Unknown"), score

  def sim_to(self, name, vec):
    return float(np.max(self.records[name]["vecs"] @ vec))

  # ---------- small frame <-> full frame ----------
  def to_small(self, box):
    return tuple(int(round(v * self.scale)) for v in box)

  def to_full(self, box):
    return tuple(int(round(v / self.scale)) for v in box)

  @staticmethod
  def xyxy(b):
    return (b[0], b[1], b[0] + b[2], b[1] + b[3])

  @staticmethod
  def xywh(b):
    return (b[0], b[1], b[2] - b[0], b[3] - b[1])

  # ---------- YOLO boxes: names by track id ----------
  def label_ids(self, frame, boxes, confs, ids, predicted, now, classes):
    """Names follow YOLO track ids. Only detected ids that are due get a vector (CPU limit);
    a predicted box keeps its id's label. classes (YOLO names, parallel to boxes): an id whose
    class changed, or that comes back from coasting, is checked at once with the full THRESHOLD.
    Returns objects with "id"."""
    self.id_names.keep_only(ids)
    self.id_names.mark_coasting([i for i, p in zip(ids, predicted) if p])
    det = [(i, c) for i, p, c in zip(ids, predicted, classes) if not p]
    due = set(self.id_names.due([i for i, _ in det], now, [c for _, c in det]))
    cls_of = dict(zip(ids, classes))
    todo = [(b, cf, i) for b, cf, i in zip(boxes, confs, ids) if i in due]
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    strict = self.id_names.strict   # ids that may now be another object go first
    strong = sorted([t for t in todo if t[1] >= self.SHOW_CONF], key=lambda t: (strict(t[2]), area(t[0])), reverse=True)
    weak = sorted([t for t in todo if t[1] < self.SHOW_CONF], key=lambda t: (strict(t[2]), t[1]), reverse=True)
    crops = [(i, self.crop(frame, b)) for b, _, i in strong[:self.MAX_OBJECTS] + weak[:self.MAX_WEAK]]
    crops = [(i, c) for i, c in crops if c is not None]
    if crops:
      for (i, _), vec in zip(crops, self.embed([c for _, c in crops])):
        old = self.id_names.get(i)
        # hysteresis: a named id keeps its name while the score stays above KEEP_THRESHOLD.
        # If the id may have moved to another object (YOLO class flip, back from coasting), the old
        # name must also still be the best match: YOLOE flips phone/remote often on the same object.
        sims = {n: self.sim_to(n, vec) for n in self.records}
        if old is not None and old[0] in sims:
          s = sims[old[0]]
          if s >= self.KEEP_THRESHOLD and (not strict(i) or max(sims, key=sims.get) == old[0]):
            self.id_names.set(i, old[0], round(s, 2), now, cls_of[i])
            continue
        label, score = self.who(vec, sims)
        self.id_names.set(i, label, round(score, 2), now, cls_of[i])
    objs = []
    for b, cf, i, p in zip(boxes, confs, ids, predicted):
      # an id still waiting for its strict check shows no name: it may be another object now
      label, score = ("Unknown", 0.0) if strict(i) else (self.id_names.get(i) or ("Unknown", 0.0))
      objs.append({"box": b, "label": label, "score": score, "conf": cf, "id": i, "predicted": p})
    best = {}   # one name per id: a detected box beats a predicted one, then the higher score
    rank = lambda o: (not o["predicted"], o["score"])
    for o in objs:
      if o["label"] != "Unknown" and (o["label"] not in best or rank(o) > rank(best[o["label"]])):
        best[o["label"]] = o
    for o in objs:
      if o["label"] != "Unknown" and best[o["label"]] is not o:
        o["label"] = "Unknown"
    # not shown: a weak detected box that is none of your objects, and a predicted Unknown box
    return [{"box": o["box"], "label": o["label"], "score": o["score"], "src": "yolo", "id": o["id"]}
            for o in objs if not (o["label"] == "Unknown" and (o["predicted"] or o["conf"] < self.SHOW_CONF))]

  @staticmethod
  def overlaps(a, b):
    """Do the boxes belong to the same object (good overlap, or one's center inside the other)."""
    if iou(a, b) > 0.3:
      return True
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]

  def new_tracker(self, order, small, box):
    """A tracker of the first available kind in order, started on box (full-res) in the small frame;
    None if OpenCV rejects the box."""
    _, trk = make_tracker(order)
    try:
      trk.init(small, self.xywh(self.to_small(box)))
    except cv2.error:
      return None
    return trk

  @staticmethod
  def match_template(gray, tpl, tw, th):
    """Best (score, small-frame box) of tpl resized to tw x th in gray, or None if that size does not fit."""
    if tw < 12 or th < 12 or tw >= gray.shape[1] or th >= gray.shape[0]:
      return None
    res = cv2.matchTemplate(gray, cv2.resize(tpl, (tw, th)), cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return mx, (loc[0], loc[1], loc[0] + tw, loc[1] + th)

  # ---------- following objects found by search mode ----------
  def start_hold(self, name, box, score, small, now):
    """Start the tracker for an object found by search mode."""
    trk = self.new_tracker(HOLD_TRACKERS, small, box)
    if trk is not None:
      self.holds[name] = {"trk": trk, "box": box, "score": score, "verified": now, "seen": now, "src": "yolo"}

  def update_holds(self, frame, small, now):
    """Moves every held object with its tracker and re-checks it with a vector. Returns the held objects."""
    out = []
    for name in list(self.holds):
      h = self.holds[name]
      ok, b = h["trk"].update(small)
      if not ok or now - h["seen"] > self.HOLD_MAX or name not in self.records:
        del self.holds[name]
        continue
      h["box"], h["src"] = self.to_full(self.xyxy(b)), "track"
      if now - h["verified"] > self.HOLD_VERIFY:      # is the tracker still on the same object?
        c = self.crop(frame, h["box"])
        s = self.sim_to(name, self.embed([c])[0]) if c is not None else 0.0
        if s < self.KEEP_THRESHOLD:
          del self.holds[name]
          continue
        h["verified"], h["seen"], h["score"] = now, now, round(s, 2)   # confirmed: keep tracking
      self.last_seen[name] = now
      out.append({"box": h["box"], "label": name, "score": h["score"], "src": h["src"], "id": None})
    return out

  # ---------- search mode (registered objects YOLO does not find) ----------
  def search(self, frame, small, now):
    missing = [n for n, r in self.records.items()
               if r["templates"] and n not in self.holds and now - self.last_seen.get(n, 0) > self.SEARCH_AFTER]
    if not missing or now - self.last_search < self.SEARCH_PERIOD:
      return
    self.last_search = now
    name = missing[self.search_turn % len(missing)]   # one object per search (CPU)
    self.search_turn += 1
    rec = self.records[name]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    idx = np.linspace(0, len(rec["templates"]) - 1, min(5, len(rec["templates"]))).astype(int)
    cands = []
    for i in idx:
      tpl = rec["templates"][i]
      w0, h0 = rec["sizes"][i] * self.scale            # size at enrollment (in the small frame)
      for s in (0.7, 1.0, 1.4):
        m = self.match_template(gray, tpl, int(w0 * s), int(h0 * s))
        if m is not None and m[0] >= self.SEARCH_SCORE:
          cands.append(m)
    cands.sort(reverse=True)
    for _, b in cands[:3]:                              # check the best 3 candidates with a vector
      box = self.to_full(b)
      c = self.crop(frame, box)
      if c is None:
        continue
      s = self.sim_to(name, self.embed([c])[0])
      if s >= self.THRESHOLD:
        self.start_hold(name, box, round(s, 2), small, now)
        self.last_seen[name] = now
        return

  # ---------- enrollment: follow the selection with a tracker and collect samples ----------
  def start_enroll(self, req, frame, small):
    name = clean_name(req.get("name"))
    if not name:
      return "Enter a valid name in the GUI (a-z, 0-9, _ or -)"
    try:
      crop = cv2.imdecode(np.frombuffer(base64.b64decode(req.get("crop", "")), np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, TypeError, cv2.error):  # bad data from the network must not kill the worker
      crop = None
    if crop is None or min(crop.shape[:2]) < self.MIN_SIZE:
      return "Selection too small, select again"
    # The selection was drawn on an earlier frame and the camera may have moved: look for it around that spot now
    raw = req.get("box", (0, 0, crop.shape[1], crop.shape[0]))
    if (not isinstance(raw, (list, tuple)) or len(raw) != 4
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw)):
      return "Selection too small, select again"   # malformed data from the network
    sx = self.to_small(raw)
    box_s = sx
    from_yolo = req.get("from_yolo") is True   # data comes from the network
    trk = None
    ref = self.embed([crop])[0]
    snapped = False
    if from_yolo:
      # clicked YOLO box: snap to the YOLO box that matches it, no template search; enroll_step creates CSRT if none
      boxes, t = self.enroll_yolo
      if time.time() - t > 0.5:   # stale boxes: do not snap to them
        boxes = []
      nb = next_chain_box(tuple(raw), boxes)
      if nb is not None:
        c = self.crop(frame, nb)   # the object may have been swapped since the click: check identity
        if c is not None and float(self.embed([c])[0] @ ref) >= self.REACQUIRE_SIM:
          box_s, snapped = self.to_small(nb), True
    else:
      tpl = cv2.resize(crop, (max(1, sx[2] - sx[0]), max(1, sx[3] - sx[1])))
      pad = max(tpl.shape[:2])
      x0, y0 = max(0, sx[0] - pad), max(0, sx[1] - pad)
      win = small[y0:min(small.shape[0], sx[3] + pad), x0:min(small.shape[1], sx[2] + pad)]
      if win.shape[0] > tpl.shape[0] and win.shape[1] > tpl.shape[1]:
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > 0.4:
          box_s = (x0 + loc[0], y0 + loc[1], x0 + loc[0] + tpl.shape[1], y0 + loc[1] + tpl.shape[0])
      _, trk = make_tracker(ENROLL_TRACKERS)
      trk.init(small, self.xywh(box_s))
    self.stop_enroll()
    self.name, self.enroll_result = name, ""
    self.enrolling, self.enroll_trk, self.ref = True, trk, ref
    full_box = self.to_full(box_s)
    self.ref_tpl = (self.make_template(crop), (full_box[2] - full_box[0], full_box[3] - full_box[1]))
    self.target, self.lost, self.last_sample = full_box, False, 0.0
    if from_yolo:   # after stop_enroll, which resets these
      self.chained, self.chain_broken, self.enroll_trk = True, not snapped, None
    verb = "Adding views to" if self.name in self.records else "Registering"
    return f"{verb} '{self.name}'. Turn it slowly in your hand, or move the camera around it"

  def enroll_step(self, frame, small, now):
    known = np.array([self.ref] + self.samples)
    if self.lost:
      # lost: search the frame with the latest sample images, restart the tracker when found
      found = self.find_by_templates(frame, small, known)
      if found is None:
        self.msg = "Lost the object, bring it back into view"
        return
      _, self.enroll_trk = make_tracker(ENROLL_TRACKERS)
      self.enroll_trk.init(small, self.xywh(self.to_small(found)))
      self.target, self.lost, self.chain_broken = found, False, True
    # follow the YOLO box that continues the last one; CSRT only when there is none
    boxes, t = self.enroll_yolo
    nb = next_chain_box(self.target, boxes) if now - t <= 0.5 else None
    if nb is not None and self.chain_broken:
      if now - self.last_gate < self.SAMPLE_GAP:  # one embed per SAMPLE_GAP; CSRT keeps following meanwhile
        nb = None
      else:
        self.last_gate = now
        c = self.crop(frame, nb)
        self.last_gate_sim = None if c is None else float(np.max(known @ self.embed([c])[0]))
        if self.last_gate_sim is None or self.last_gate_sim < self.REACQUIRE_SIM:
          nb = None
    if nb is not None:
      box, self.chained, self.chain_broken, self.enroll_trk = nb, True, False, None
    else:
      if self.enroll_trk is None:      # the chain just broke: start CSRT from the last chain box
        _, self.enroll_trk = make_tracker(ENROLL_TRACKERS)
        self.enroll_trk.init(small, self.xywh(self.to_small(self.target)))
      ok, b = self.enroll_trk.update(small)
      if not ok:
        self.lost, self.chain_broken = True, True
        self.msg = "Lost the object, bring it back into view"
        return
      box = self.to_full(self.xyxy(b))
      self.chained, self.chain_broken = False, True
    self.target = box
    if now - self.last_sample < self.SAMPLE_GAP:
      return
    c = self.crop(frame, box)
    if c is None:
      self.msg = "Object too small, move closer"
      return
    vec = self.embed([c])[0]
    sim = self.last_sim = float(np.max(known @ vec))
    refit = None if self.chained else self.refit_box(frame, small, box, known, sim, now)
    if refit is not None:              # YOLO box with the right shape: sample from it
      box, c, vec, sim = refit
      self.last_sim = sim
    if sim < (self.CHAIN_SIM if self.chained else self.ENROLL_SIM):  # drifted to something else
      self.lost, self.chain_broken = True, True
      self.msg = f"Tracker drifted (match {sim:.2f}), bring the object back"
      return
    self.last_sample = now
    if self.samples and float(np.max(np.array(self.samples[-5:]) @ vec)) > (self.CHAIN_DIVERSITY if self.chained else self.DIVERSITY):
      self.msg = f"Turn the object slowly (or move the camera) (match {sim:.2f})"
      return
    self.samples.append(vec)
    # also save the sample with tight and loose crops: the YOLO box may differ from the tracker box
    extra = [self.crop(frame, box, m) for m in self.CROP_MARGINS if m != self.MARGIN]
    extra = [e for e in extra if e is not None]
    if self.ROTATE_VIEWS:              # the same view turned 90 degrees (upright <-> lying)
      extra += [cv2.rotate(e, cv2.ROTATE_90_CLOCKWISE) for e in [c] + extra]
    if extra:
      self.extra_vecs.extend(self.embed(extra))
    self.templates.append(self.make_template(c))
    self.sizes.append((box[2] - box[0], box[3] - box[1]))
    if self.ROTATE_VIEWS:              # search mode can find it turned, too
      self.templates.append(self.make_template(cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)))
      self.sizes.append((box[3] - box[1], box[2] - box[0]))
    self.msg = f"Tracking (match {sim:.2f}), keep moving"
    if len(self.samples) >= self.SAMPLES:
      self.save()

  def refit_box(self, frame, small, box, known, cur_sim, now):
    """If a recent YOLO box covers the tracked object with a different shape (e.g. the pen was turned
    from upright to lying), and its vector matches the object better than the tracker box does
    (so it never jumps to a similar neighbouring object), switch the tracker to that box.
    Returns (box, crop, vec, sim) or None."""
    boxes, t = self.enroll_yolo
    if now - t > 0.5:
      return None
    best = None
    for yb in boxes:
      if not self.overlaps(box, yb) or iou(box, yb) >= self.REFIT_IOU:
        continue                       # another object, or the same shape anyway
      c = self.crop(frame, yb)
      if c is None:
        continue
      vec = self.embed([c])[0]
      sim = float(np.max(known @ vec))
      if sim >= self.REFIT_SIM and sim > cur_sim and (best is None or sim > best[3]):
        best = (yb, c, vec, sim)
    if best is None:
      return None
    trk = self.new_tracker(ENROLL_TRACKERS, small, best[0])
    if trk is None:
      return None
    self.enroll_trk, self.target = trk, best[0]
    return best

  def make_template(self, crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    s = TEMPLATE_SIZE / max(g.shape[:2])
    return cv2.resize(g, (max(1, int(g.shape[1] * s)), max(1, int(g.shape[0] * s))))

  def find_by_templates(self, frame, small, known):
    """Search the frame for an object lost during enrollment, using the selection + latest sample images."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    best = None
    for tpl, (w0, h0) in [self.ref_tpl] + list(zip(self.templates, self.sizes))[-3:]:
      m = self.match_template(gray, tpl, int(w0 * self.scale), int(h0 * self.scale))
      if m is not None and m[0] >= self.SEARCH_SCORE and (best is None or m[0] > best[0]):
        best = m
    if best is None:
      return None
    box = self.to_full(best[1])
    c = self.crop(frame, box)
    if c is None or float(np.max(known @ self.embed([c])[0])) < self.REACQUIRE_SIM:
      return None
    return box

  def save(self):
    vecs = np.array(self.samples + list(self.extra_vecs))
    templates, sizes = list(self.templates), np.array(self.sizes, dtype=float)
    old = self.records.get(self.name)
    if old is not None:
      vecs = np.vstack([old["vecs"], vecs])[-self.MAX_SAMPLES:]
      templates = (old["templates"] + templates)[-self.MAX_SAMPLES:]
      sizes = np.vstack([old["sizes"], sizes])[-self.MAX_SAMPLES:] if len(old["sizes"]) else sizes
    tpl_arr = np.empty(len(templates), dtype=object)
    tpl_arr[:] = templates
    np.savez(f"{self.DIR}/{self.name}.npz", vecs=vecs, templates=tpl_arr, sizes=sizes)
    self.set_records({**self.records, self.name: {"vecs": vecs, "templates": templates, "sizes": sizes}})
    self.msg, self.enroll_result = f"Saved '{self.name}' ({len(vecs)} vectors)", "saved"
    print(self.msg, flush=True)
    self.stop_enroll()

  def drop_labels(self):
    """Forget every stored label (records or threshold changed), on the worker thread or before it starts."""
    self.id_names.clear()

  def set_records(self, records):
    """The only place self.records changes (worker thread only).

    The dict is replaced, never mutated, so run() can read it from the other thread.
    Cached labels are dropped, since they may name an object that was just deleted.
    """
    self.records = records
    self.drop_labels()

  def delete(self, name):
    if name not in self.records:  # only names that really exist; never a path from the network
      return f"Unknown object: {name!r}"
    if self.enrolling and self.name == name:
      self.stop_enroll()
      self.enroll_result = "cancelled"
    try:
      os.remove(os.path.join(self.DIR, f"{name}.npz"))
    except FileNotFoundError:
      pass
    self.set_records({k: v for k, v in self.records.items() if k != name})
    return f"Deleted '{name}'"

  def stop_enroll(self):
    self.enrolling, self.enroll_trk, self.ref, self.target, self.lost = False, None, None, None, False
    self.chained = self.chain_broken = False
    self.last_gate = 0.0
    self.last_sim = self.last_gate_sim = None
    self.samples, self.templates, self.sizes, self.extra_vecs = [], [], [], []

  # ---------- worker: runs on every new frame ----------
  def worker(self):
    runs, t0 = 0, time.time()
    last_fid, last_yolo_at = -1, 0.0
    while self.running:
      if time.time() - t0 >= 1.0:
        self.vec_fps = runs / max(time.time() - t0, 1e-6)
        runs, t0 = 0, time.time()
      with self.lock:
        yolo = self.yolo if self.yolo_new else None
        self.yolo_new = False
        # use the frame of a new YOLO message, otherwise the newest frame
        fid = yolo["frame_id"] if yolo is not None and yolo["frame_id"] in self.frames else \
              (next(reversed(self.frames)) if self.frames else -1)
        item = self.frames.get(fid)
        req, self.select_req = self.select_req, None
        cancel, self.cancel_req = self.cancel_req, False
        delete, self.delete_req = self.delete_req, None
        relabel, self.relabel_req = self.relabel_req, False
      if relabel:
        self.drop_labels()
      if cancel and self.enrolling:
        self.stop_enroll()
        with self.lock:
          self.msg, self.enroll_result = "Cancelled", "cancelled"
      if delete is not None:
        msg = self.delete(delete)
        with self.lock:
          self.msg = msg
        print(msg, flush=True)
      # A camera frame arrives before YOLO's boxes for it. Wait for the boxes: a frame alone is
      # used only when YOLO has been silent for YOLO_WAIT s. A new YOLO message is never dropped,
      # even for a frame already done (that dropped most messages and made names blink).
      if yolo is not None:
        last_yolo_at = time.time()
      stale = time.time() - last_yolo_at >= self.YOLO_WAIT
      if item is None or (req is None and yolo is None and (fid == last_fid or not stale)):
        time.sleep(0.005)
        continue
      last_fid = fid
      w, h, yuv = item
      now = time.time()
      frame = cv2.cvtColor(np.frombuffer(yuv, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
      self.scale = TRACK_W / w
      small = cv2.resize(frame, (TRACK_W, int(h * self.scale)))

      if yolo is not None:   # YOLO boxes at full resolution; start_enroll and enroll_step read them
        sx, sy = w / yolo["width"], h / yolo["height"]
        boxes_in = [tuple(int(v) for v in scale_box(b, sx, sy)) for b in yolo["boxes"]]
        pred_in = yolo.get("predicted") or [False] * len(boxes_in)
        self.enroll_yolo = ([b for b, n, p in zip(boxes_in, yolo["names"], pred_in)   # detected boxes only
                             if n not in self.IGNORE and not p], now)

      if req is not None:
        msg = self.start_enroll(req, frame, small)
        with self.lock:
          self.msg = msg
        print(msg, flush=True)

      objects = []
      if self.enrolling:
        self.enroll_step(frame, small, now)
      else:
        # 1) YOLO boxes, named by track id
        if yolo is not None:
          confs_in = yolo.get("confs") or [1.0] * len(boxes_in)
          kept = [(b, cf, i, p, n) for b, n, cf, i, p in zip(boxes_in, yolo["names"], confs_in, yolo["ids"], pred_in)
                  if n not in self.IGNORE]
          objects = self.label_ids(frame, [k[0] for k in kept], [k[1] for k in kept],
                                   [k[2] for k in kept], [k[3] for k in kept], now, [k[4] for k in kept])
          self.yolo_objects, self.yolo_objects_time = objects, now
        elif now - self.yolo_objects_time < 0.5:
          objects = list(self.yolo_objects)
        # id-labelled objects are not held by KCF; a search hold with the same name is dropped
        for o in objects:
          if o["label"] != "Unknown":
            self.holds.pop(o["label"], None)
            self.last_seen[o["label"]] = now
        # 2) objects found by search mode, followed by their trackers
        named = self.update_holds(frame, small, now)
        objects = [o for o in objects
                   if o["label"] != "Unknown" or not any(self.overlaps(o["box"], n["box"]) for n in named)] + named
        # 3) search for registered objects not seen for a while
        self.search(frame, small, now)
      runs += 1
      self.log(objects, now)

      with self.lock:
        self.out_objects = objects
        self.frame_size = (w, h)

  def log(self, objects, now):
    """A summary in the terminal every LOG_EVERY s, for tuning the threshold and reporting problems."""
    if not self.LOG_EVERY or now - self.last_log < self.LOG_EVERY:
      return
    self.last_log = now
    if self.enrolling:
      src = "lost" if self.lost else "chain" if self.chained else "csrt"
      f = lambda v: "-" if v is None else f"{v:.2f}"
      print(f"[enroll] {self.name} {len(self.samples)}/{self.SAMPLES} | src {src} broken {self.chain_broken} "
            f"sim {f(self.last_sim)} gate {f(self.last_gate_sim)} | {self.msg}", flush=True)
    elif objects or self.records:
      items = ", ".join(f"{o['label']} {o['score']:.2f} ({o['src']} #{str(o.get('id'))[-4:]})" for o in
                        sorted(objects, key=lambda o: -o["score"])) or "no objects"
      print(f"[scores] thr {self.THRESHOLD:.2f}/{self.KEEP_THRESHOLD:.2f} | {items}", flush=True)

  # ---------- commands ----------
  def handle_cmd(self, c):
    """Only records the request; the worker thread acts on it (see __init__)."""
    if not isinstance(c, dict):
      return
    cmd = c.get("cmd")
    with self.lock:
      if cmd == "select":
        self.select_req = c
      elif cmd == "cancel":
        self.cancel_req = True
      elif cmd == "delete":
        name = clean_name(c.get("name"))
        if name:
          self.delete_req = name
        else:
          self.msg = f"Unknown object: {c.get('name')!r}"
      elif cmd == "threshold":
        try:
          d = float(c.get("delta", 0))
        except (TypeError, ValueError):
          return
        self.THRESHOLD = round(min(1.0, max(0.0, self.THRESHOLD + d)), 2)
        self.KEEP_THRESHOLD = round(min(1.0, max(0.0, self.KEEP_THRESHOLD + d)), 2)
        self.relabel_req = True

  def store_frame(self, data):
    fid, w, h = HEADER.unpack_from(data)
    if len(data) != HEADER.size + w * h * 3 // 2:
      return
    with self.lock:
      self.frames[fid] = (w, h, data[HEADER.size:])
      while len(self.frames) > FRAME_BUFFER:
        self.frames.popitem(last=False)

  def run(self):
    poller = zmq.Poller()
    for s in (full_sock, yolo_sock, cmd_sock):
      poller.register(s, zmq.POLLIN)
    worker = threading.Thread(target=self.worker, daemon=True)
    worker.start()
    last_pub = 0.0
    try:
      while True:
        poller.poll(50)
        while cmd_sock.poll(0):
          try:
            self.handle_cmd(cmd_sock.recv_json())
          except ValueError:  # not valid JSON: ignore instead of crashing
            pass
        while full_sock.poll(0):
          self.store_frame(full_sock.recv())
        if yolo_sock.poll(0):
          y = yolo_sock.recv_json()
          with self.lock:
            self.yolo, self.yolo_new = y, True
        if time.time() - last_pub < 0.02:
          continue
        last_pub = time.time()
        with self.lock:
          out_sock.send_json({
            "objects": [{"box": list(o["box"]), "label": o["label"], "score": o["score"], "src": o["src"],
                         "id": o.get("id")}
                        for o in self.out_objects],
            "width": self.frame_size[0],
            "height": self.frame_size[1],
            "threshold": self.THRESHOLD,
            "fps": round(self.vec_fps, 2),
            "records": {k: len(v["vecs"]) for k, v in self.records.items()},
            "enroll": {"on": self.enrolling, "name": self.name, "count": len(self.samples),
                       "total": self.SAMPLES, "msg": self.msg, "result": self.enroll_result,
                       "target": list(self.target) if self.enrolling and self.target and not self.lost else None},
          })
    except KeyboardInterrupt:
      pass
    finally:
      self.running = False
      worker.join(timeout=3)
      ctx.destroy(linger=0)


if __name__ == "__main__":
  ObjectRecognitionBackend().run()
