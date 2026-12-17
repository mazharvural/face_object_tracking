# face_object_tracking

Real-time **face recognition** and **object recognition** on an **Orange Pi 5**, with a PySide6 desktop
app on the PC to watch the camera, see the names and register new people and objects.

The Pi does all the heavy work (detection, tracking, recognition). The PC only shows the video and sends
commands. Both pipelines run at the same time; the PC window has a **Face | Object** tab for each.

- Faces: YOLOv8n-face finds them, FaceNet turns each face into a vector, the vector is compared with the
  registered people.
- Objects: a narrowed YOLOE model (~90 household words) finds them, an own ByteTrack-style tracker gives
  every box a stable id, a YOLOv8n-cls embedder turns each box into a vector, and the **name follows the
  track id**, so it does not jump between objects or blink.
- Objects YOLO never finds are still found by a template-based **search mode**.
- Register an object by clicking its box (or dragging a box) and turning it slowly in front of the camera.

---

## How it fits together

```mermaid
flowchart LR
  subgraph PI[Orange Pi 5]
    CAM[camera_capture.py]
    FY[yolo_processing.py<br/>face detector]
    FV[face_vectors.py<br/>face recognition]
    OY[yolo_objects.py<br/>object detector + tracker]
    OV[object_vectors.py<br/>object recognition]
    RUN[run_backend.py<br/>starts / stops all]
  end
  subgraph PC
    GUI[gui/combined_gui.py]
  end

  CAM -- small frames 160x120 --> FY
  CAM -- small frames 160x120 --> OY
  CAM -- full frames --> FV
  CAM -- full frames --> OV
  FY -- face boxes :9998 --> FV
  OY -- object boxes + ids :9994 --> OV
  FY -- :9998 --> GUI
  OY -- :9994 --> GUI
  CAM -- H.264 video :9999 --> GUI
  CAM -. beacon 5005/udp .-> GUI
  FV -- names :9996 --> GUI
  OV -- names :9992 --> GUI
  GUI -- commands :9995 --> FV
  GUI -- commands :9991 --> OV
```

Every box is its own process; they talk over **ZeroMQ**. The work always happens in two steps:

1. **Detect** on a small 160×120 frame: fast, answers *where* a face / object is.
2. **Recognise** on the full frame: crop that spot, turn it into a vector with an embedding model, and
   compare it with the registered vectors (cosine similarity). Answers *who / what* it is.

Every camera frame gets a `frame_id`, so a box found on a small frame is cropped from the **same** full frame.

---

## The files

### Orange Pi side

| File | What it does | Without it |
|---|---|---|
| `ports.py` | Every port and ipc address, in one place | Nothing starts (everyone imports it) |
| `camera_capture.py` | Reads the camera; sends H.264 video to the PC, small frames to both YOLOs, full frames to both `*_vectors.py`; broadcasts an `orange-cam` beacon so the GUI finds the Pi; sends the Pi's CPU/RAM; reconnects if the camera drops | No video, no detection; the GUI cannot find the Pi |
| `run_backend.py` | Starts all backend scripts in one terminal, stops them all on Ctrl+C, warns if a port is already taken | You start five scripts in five terminals |

**Face pipeline**

| File | What it does |
|---|---|
| `yolo_processing.py` | Finds faces on the small frame (`yolov8n-face_ncnn_model`) and publishes the boxes |
| `face_vectors.py` | Crops each face from the full frame, FaceNet (`facenet_ncnn_model`) → vector → compare with `faces/*.npy`. A cache skips faces that stay in place (known 1.5 s, unknown 0.4 s). Handles enroll / cancel / delete / threshold commands from the GUI |

**Object pipeline**

| File | What it does |
|---|---|
| `yolo_objects.py` | Finds objects with YOLOE (`yoloe-26n-home_ncnn_model`), drops duplicate and whole-scene boxes, gives each box a track id, publishes boxes + ids + classes + confidences |
| `yolo_raw.py` | Runs the YOLOE NCNN model directly (letterbox + decode) instead of the heavy ultralytics wrapper |
| `tracker.py` | Small ByteTrack: stable ids, two-stage strong/weak matching, a Kalman filter that lets a briefly missed box coast on its predicted path for ~0.5 s. A person box never takes an object's id |
| `id_names.py` | Track id → name book. Re-checks each id about once a second (not every frame). An id whose YOLO class flipped or that comes back from coasting must pass the full threshold again |
| `object_vectors.py` | Crops the boxes, YOLOv8n-cls embedder (`yolov8n_cls_embed_ncnn`, 1280-d) → compare with `objects/*.npz`. Hysteresis: a name needs 0.75 to start and stays while above 0.65. **Search mode** scans for registered objects that have not been seen, with small templates saved at enrollment, and follows a hit with a KCF tracker. **Enrollment**: follows the selected object (YOLO box chain, CSRT tracker as fallback), collects 40 views, each also saved with tight/loose crops and rotated 90° (so a pen registered upright is also recognised lying down) |
| `box_match.py` | Box helpers shared with the GUI: IoU, "same object?", click picking, scaling between frame sizes |
| `enroll_chain.py` | During enrollment: which YOLO box in the new frame continues the old one. If two boxes fit equally well it stops instead of guessing |

**CPU cores.** The Orange Pi 5 has little cores 0–3 and big cores 4–7. Each script pins itself:

| Cores | Job |
|---|---|
| 0, 1 | Camera capture and encoding |
| 2, 3 | I/O threads of the four pipeline scripts |
| 2, 4, 5 | Face YOLO and object YOLO (shared) |
| 3, 6, 7 | FaceNet and object embedder (shared) |

With `--only face` or `--only object` one side gets the whole pool. `NCNN_THREADS = 1` in every job.

### PC side (`gui/`)

| File | What it does |
|---|---|
| `combined_gui.py` | The main window (run this): Face / Object tabs and the status line. An enrollment keeps running if you switch tabs (`Face (enrolling…)`) |
| `common.py` | `VideoThread` does all network work (decoding video, listening to the four streams, finding the Pi by its beacon) so the window never freezes; `CameraWindow` is the base layout. A backend that goes silent shows ✗ |
| `face_panel.py` | Face tab: registered people, enroll by name, delete |
| `object_panel.py` | Object tab: registered objects, select an object on the video (click a box or drag one), enroll, delete. Boxes come from YOLO at ~30 FPS, names by track id at ~13 FPS, so boxes move smoothly and the name stays on the right box |
| `video_view.py` | The video widget; catches clicks and drags while selecting |
| `boxes.py` | Which name goes on which face box |

### Models (needed at runtime, NCNN format for ARM)

| Folder | Job | Size |
|---|---|---|
| `yolov8n-face_ncnn_model/` | Face detector | 12 MB |
| `facenet_ncnn_model/` | Face → vector | 45 MB |
| `yoloe-26n-home_ncnn_model/` | Object detector (~90 words) | 11 MB |
| `yolov8n_cls_embed_ncnn/` | Object → vector | 2.8 MB |

### One-off tools (PC, not used at runtime)

- `export_detector.py` narrows `yoloe-26n-seg-pf.pt` (4585 classes, ~290 ms per frame on a PC) to the
  words in `WORDS` (~55 ms) and exports it to NCNN. Add a word there if an object is never found.
- `export_embedder.py` removes the classification layer of `yolov8n-cls.pt` and exports the pooled
  1280-d vector to NCNN.

The `.pt` source files are not in the repo (see `.gitignore`); download them from Ultralytics if you need to re-export.

### Data (not in the repo)

- `faces/` registered people (`<name>.npy`), `objects/` registered objects (`<name>.npz`: vectors +
  small grey templates for search mode). Both are git-ignored; they live on the Pi.

---

## Ports

| Port | Stream |
|---|---|
| 9999 | H.264 video (PUB) |
| 9998 | Face YOLO boxes (PUB) |
| 9996 | Face results (PUB) |
| 9995 | Face commands (PULL) |
| 9994 | Object YOLO boxes (PUB) |
| 9992 | Object results (PUB) |
| 9991 | Object commands (PULL) |
| 5005/udp | `orange-cam` beacon, so the GUI finds the Pi |

Between the Pi's own processes: `ipc:///tmp/orange_cam_yolo` (small frames), `ipc:///tmp/orange_cam_full` (full frames).

> The command ports accept commands from anyone on the network. Names are checked (`a-z 0-9 _ -`, at most
> 32 characters) before they become file names, but run this on a network you trust.

---

## Running

**Requirements**

- Orange Pi: Python 3, `pyzmq`, `av`, `psutil`, `ncnn`, `numpy`, `opencv-contrib-python` (for the CSRT/KCF
  trackers), `ultralytics` (face detector), `pyyaml`
- PC: Python 3, `PySide6`, `av`, `pyzmq`, `numpy`, `opencv-python`

**On the Orange Pi** (copy this folder to the Pi first; stop old services that use the same ports):

```bash
python3 run_backend.py               # everything
python3 run_backend.py --only face   # or only one pipeline
python3 run_backend.py --only object
```

**On the PC:**

```bash
python3 gui/combined_gui.py                # finds the Pi by its beacon
python3 gui/combined_gui.py 192.168.1.50   # or a known IP
```

The status line shows display, camera and YOLO FPS, the Pi's CPU and RAM, `Face ✓ · Object ✓`
(✗ = that backend is silent), and the open tab's recognition FPS and threshold.

**Register a person:** Face tab → type a name → *Start enrollment* → look at the camera and move your head a little.

**Register an object:** Object tab → type a name → *Select object* → click its orange box (or drag a box
around it) → turn it slowly in your hand or move the camera until the counter reaches 40/40.

---

## Tests

The tests run on a PC without a Pi or a camera:

```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install pytest
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests -q
```

---

## Later

- systemd services for `run_backend.py` (start it by hand for now)
- The Pi gets hot (~83 °C) with both pipelines running and no fan

## Credits

Detection and classification models are from [Ultralytics](https://github.com/ultralytics/ultralytics)
(YOLOv8, YOLOE; AGPL-3.0), run with [ncnn](https://github.com/Tencent/ncnn).
