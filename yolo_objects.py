import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # tracker's small matrices: no BLAS threads fighting ncnn for cores
import numpy as np

IO_CPUS = {2, 3}  # little cores, next to the camera on 0-1
YOLO_CPUS = {2, 4, 5}  # shared by both YOLOs: two big cores + spare little core 2

def pin(cpus):
  try:
    os.sched_setaffinity(0, cpus)
  except OSError:
    pass

pin(IO_CPUS)
import zmq

from ports import OBJECT_YOLO_PORT, YOLO_IPC

YOLO_W, YOLO_H = 160, 120          # must match camera_capture.py
FRAME_BYTES = YOLO_W * YOLO_H * 3
IMGSZ = 160                        # must match IMGSZ in export_detector.py
BIG_BOX = 0.5                      # boxes bigger than this share of the image are dropped (the whole scene taken as an "object")
CONF = 0.10                        # low: weak boxes are sent too; object_vectors.py shows those under SHOW_CONF
                                   # only if they look like a registered object (no crowd of Unknowns)
MODEL = "yoloe-26n-home_ncnn_model"  # made by export_detector.py (YOLOE, ~90 everyday/general words)
IGNORE = {"person", "car", "bus"}  # these boxes never remove other boxes (same as object_vectors.py)
DUP_CONTAIN = 0.5                  # if more than this share of a box lies inside a more confident box...
DUP_SIZE = 0.25                    # ...and its area is more than this share of that box, it is a second box of the same object


def drop_duplicates(boxes, confs, names):
  """YOLOE sometimes splits one object into two overlapping boxes (even class-agnostic NMS misses it). Drops the less confident one.
  Small objects on a big one (a phone on a laptop) are kept thanks to DUP_SIZE."""
  keep = []
  for i in np.argsort(confs)[::-1]:
    a = boxes[i]
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    dup = False
    if names[i] not in IGNORE:
      for j in keep:
        if names[j] in IGNORE:
          continue
        b = boxes[j]
        area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        if inter / area_a > DUP_CONTAIN and area_a / area_b > DUP_SIZE:
          dup = True
          break
    if not dup:
      keep.append(i)
  return sorted(keep)
NCNN_THREADS = 1                   # one per core in YOLO_CPUS

context = zmq.Context()
frame_socket = context.socket(zmq.SUB)
frame_socket.setsockopt(zmq.CONFLATE, 1)
frame_socket.setsockopt(zmq.SUBSCRIBE, b"")
frame_socket.setsockopt(zmq.RCVTIMEO, 3000)
frame_socket.connect(YOLO_IPC)

yolo_socket = context.socket(zmq.PUB)
yolo_socket.bind(f"tcp://0.0.0.0:{OBJECT_YOLO_PORT}")

pin(YOLO_CPUS)
import time
import ncnn
from yolo_raw import letterbox, decode, load_names
from tracker import Tracker, message_fields

# manual runs: model path is relative to the script folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))

net = ncnn.Net()
net.opt.num_threads = NCNN_THREADS
net.load_param(f"{MODEL}/model.ncnn.param")
net.load_model(f"{MODEL}/model.ncnn.bin")
names_map = load_names(MODEL)

# Startup check: the raw output must be (4 + number of classes, anchors)
_chw, _ = letterbox(np.zeros((YOLO_H, YOLO_W, 3), np.uint8), IMGSZ)
with net.create_extractor() as ex:
  ex.input("in0", ncnn.Mat(_chw).clone())
  _, _out = ex.extract("410")
  _shape = np.array(_out).shape
if len(_shape) != 2 or _shape[0] != 4 + len(names_map):
  raise SystemExit(f"Unexpected model output shape {_shape}, expected ({4 + len(names_map)}, N): wrong model or export?")

# The model alone reaches ~40 FPS. The old cap was 25: at 30, video froze every ~2 s. 30 matches the
# camera and lets the GUI boxes follow objects at 30 FPS, but it is not yet tested on the Pi:
# if video freezes or [slow] lines appear, go back to 25. 0 = no cap.
MAX_FPS = 30
SLOW_MS = 150  # log any frame whose wait for the camera or whose processing takes longer than this

frame_count = 0
start_time = time.time()
last_send = 0.0
fps = 0.0
connected = False
# start_id uses wall time, so a restart never reuses ids; track times use the monotonic clock
tracker = Tracker(YOLO_W, YOLO_H, start_id=int(time.time() * 1000), ignore=IGNORE)
try:
  while True:
    t_wait = time.time()
    try:
      data = frame_socket.recv()
    except zmq.Again:
      if connected:
        print("Camera feed lost, waiting...", flush=True)
      connected = False
      continue
    if not connected:
      print("Connected", flush=True)
      connected = True
    if len(data) != 8 + FRAME_BYTES:
      print(f"Wrong frame size {len(data) - 8}, expected {FRAME_BYTES}: is camera_capture.py at {YOLO_W}x{YOLO_H}?", flush=True)
      continue

    t_got = time.time()
    frame_id = int.from_bytes(data[:8], "little")
    frame_np = np.frombuffer(data, dtype=np.uint8, offset=8).reshape(YOLO_H, YOLO_W, 3).copy()
    # raw NCNN output; decode() applies class-agnostic NMS so one object does not get "cup" + "mug" boxes
    chw, pad = letterbox(frame_np, IMGSZ)
    with net.create_extractor() as ex:
      ex.input("in0", ncnn.Mat(chw).clone())
      _, out = ex.extract("410")
      raw = np.array(out)
    boxes, confs, cls_ids = decode(raw, CONF, pad, YOLO_W, YOLO_H)
    t_model = time.time()

    frame_count += 1
    elapsed = time.time() - start_time
    if elapsed >= 1.0:
      fps = frame_count / elapsed
      frame_count = 0
      start_time = time.time()

    names = [names_map[c] for c in cls_ids]
    keep = drop_duplicates(boxes, confs, names)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else np.zeros(0)
    keep = [i for i in keep if areas[i] <= BIG_BOX * YOLO_W * YOLO_H]
    tracks = tracker.update(boxes[keep].tolist(), confs[keep].tolist(), cls_ids[keep].tolist(),
                            [names[i] for i in keep], time.monotonic())
    t_track = time.time()
    yolo_socket.send_json({
      "width": YOLO_W,
      "height": YOLO_H,
      "frame_id": frame_id,
      **message_fields(tracks),
      "fps": round(fps, 2),
    })
    t_done = time.time()
    wait_ms, work_ms = (t_got - t_wait) * 1000, (t_done - t_got) * 1000
    if wait_ms > SLOW_MS or work_ms > SLOW_MS:
      print(f"[slow] {time.strftime('%H:%M:%S')} frame {frame_id}: camera wait {wait_ms:.0f} ms, work {work_ms:.0f} ms (model {(t_model - t_got) * 1000:.0f}, tracker {(t_track - t_model) * 1000:.0f} ms, {len(tracker.tracks)} tracks)", flush=True)
    if MAX_FPS:
      sleep = 1.0 / MAX_FPS - (t_done - last_send)
      if sleep > 0:
        time.sleep(sleep)
      last_send = time.time()
except KeyboardInterrupt:
  pass
finally:
  yolo_socket.close()
  frame_socket.close()
  context.term()
