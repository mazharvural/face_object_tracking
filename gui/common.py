"""Shared parts of the combined GUI: network thread (video + both pipelines) and the base window."""
import json
import socket
import time
import traceback

import av
import zmq
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ports import (  # combined_v3/ports.py; the entry script puts combined_v3/ on sys.path
  BEACON_MESSAGE, BEACON_PORT, FACE_COMMAND_PORT, FACE_RESULT_PORT, FACE_YOLO_PORT,
  OBJECT_COMMAND_PORT, OBJECT_RESULT_PORT, OBJECT_YOLO_PORT, VIDEO_PORT,
)

YOLO_MAX_AGE = 0.5   # s; older boxes are not drawn
SILENT_AFTER = 1.0   # s; a stream this quiet counts as stopped
NO_VIDEO_AFTER = 3.0

LABEL_BG = QColor(0, 0, 0, 160)


def parse_meta(meta):
  """camera_capture.py's JSON next to each video packet -> {"fps", "cpu", "ram"}; bad or missing = 0.0."""
  try:
    data = json.loads(meta)
  except ValueError:
    data = {}
  if not isinstance(data, dict):
    data = {}
  out = {}
  for key in ("fps", "cpu", "ram"):
    try:
      out[key] = float(data.get(key, 0))
    except (TypeError, ValueError):
      out[key] = 0.0
  return out


class StreamState:
  """The newest message of one stream and when it came, so stale messages can be ignored."""

  def __init__(self):
    self.message = None
    self.time = 0.0

  def update(self, message, now):
    self.message, self.time = message, now

  def current(self, now, max_age):
    """The message if it is younger than max_age seconds, else None."""
    if self.message is None or now - self.time > max_age:
      return None
    return self.message


def vbox(parent, *widgets):
  layout = QVBoxLayout(parent)
  for w in widgets:
    layout.addWidget(w)
  return layout


class VideoThread(QThread):
  """All network work, so the GUI thread never blocks. Listens to the face and the object pipeline.

  make_boxes = {"face": fn, "object": fn}; each fn(w, h, yolo, result) runs here and returns
  [(x1, y1, x2, y2, text, QColor), ...] in frame coordinates. yolo is None when that YOLO is
  silent or too old; result is {} when that backend is silent.
  """
  status = Signal(str)
  host_found = Signal(str)
  frame_ready = Signal(QImage, dict, dict)  # frame, {"face": boxes, "object": boxes}, stats
  face_state = Signal(dict)                 # latest face_vectors message, {} = offline
  object_state = Signal(dict)               # latest object_vectors message, {} = offline

  STREAMS = ("face_yolo", "face_result", "object_yolo", "object_result")
  PORTS = {
    "face_yolo": FACE_YOLO_PORT, "face_result": FACE_RESULT_PORT,
    "object_yolo": OBJECT_YOLO_PORT, "object_result": OBJECT_RESULT_PORT,
  }

  def __init__(self, host, make_boxes):
    super().__init__()
    self.host = host
    self.make_boxes = make_boxes
    self.running = True
    self.streams = {name: StreamState() for name in self.STREAMS}
    self.cam = {"fps": 0.0, "cpu": 0.0, "ram": 0.0}

  def frame_output(self, w, h, now):
    """Boxes for both modes and the stats for one decoded w x h frame."""
    boxes, stats = {}, {"cam": self.cam["fps"], "cpu": self.cam["cpu"], "ram": self.cam["ram"]}
    for mode in ("face", "object"):
      yolo = self.streams[f"{mode}_yolo"].current(now, YOLO_MAX_AGE)
      result = self.streams[f"{mode}_result"].current(now, SILENT_AFTER) or {}
      boxes[mode] = self.make_boxes[mode](w, h, yolo, result)
      stats[f"{mode}_yolo"] = float(yolo.get("fps", 0)) if yolo else 0.0
    return boxes, stats

  def store(self, name, message, now):
    """Keep a stream's newest message; a result message also goes to its panel."""
    self.streams[name].update(message, now)
    if name == "face_result":
      self.face_state.emit(message)
    elif name == "object_result":
      self.object_state.emit(message)

  def check_silent(self, now):
    """A backend quiet for SILENT_AFTER seconds is reported offline ({}) once."""
    for name, signal in (("face_result", self.face_state), ("object_result", self.object_state)):
      stream = self.streams[name]
      if stream.message is not None and stream.current(now, SILENT_AFTER) is None:
        stream.message = None
        signal.emit({})

  def run(self):
    try:
      if self.host is None:
        self.status.emit("Searching for Orange Pi...")
        self.host = self.find_orange_pi()
        if self.host is None:
          return
        self.status.emit(f"Found Orange Pi: {self.host}, waiting for video...")
      else:
        self.status.emit(f"Connecting to {self.host}, waiting for video...")
      self.host_found.emit(self.host)
      self.receive_video()
    except Exception as e:  # without this the thread dies silently and the window freezes
      traceback.print_exc()
      self.status.emit(f"Error: {e}  (restart the app)")

  def stop(self):
    self.running = False
    self.wait()

  def find_orange_pi(self):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", BEACON_PORT))
    s.settimeout(1.0)  # so self.running is checked every second
    try:
      while self.running:
        try:
          data, addr = s.recvfrom(1024)
        except socket.timeout:
          continue
        if data == BEACON_MESSAGE:
          return addr[0]
      return None
    finally:
      s.close()

  def subscribe(self, ctx, port, topic=b"", conflate=False):
    s = ctx.socket(zmq.SUB)
    if conflate:
      s.setsockopt(zmq.CONFLATE, 1)  # keep only the latest message
    s.setsockopt(zmq.SUBSCRIBE, topic)
    s.connect(f"tcp://{self.host}:{port}")
    return s

  def receive_video(self):
    ctx = zmq.Context()
    video_sock = self.subscribe(ctx, VIDEO_PORT, b"video")
    socks = {name: self.subscribe(ctx, self.PORTS[name], conflate=True) for name in self.STREAMS}
    poller = zmq.Poller()
    for s in (video_sock, *socks.values()):
      poller.register(s, zmq.POLLIN)

    codec = av.CodecContext.create("h264", "r")
    last_packet = time.monotonic()
    try:
      while self.running:
        ready = dict(poller.poll(500))  # timeout so self.running is checked
        now = time.monotonic()

        for name, sock in socks.items():
          if sock in ready:
            self.store(name, sock.recv_json(), now)
        self.check_silent(now)

        if video_sock not in ready:
          if now - last_packet > NO_VIDEO_AFTER:
            self.status.emit(f"{self.host}: no video (is camera_capture running?)")
          continue
        last_packet = now

        frame = self.decode_latest(video_sock, codec)
        if frame is None:
          continue
        rgb = frame.to_ndarray(format="rgb24")
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        boxes, stats = self.frame_output(w, h, now)
        self.frame_ready.emit(image.copy(), boxes, stats)  # copy: QImage borrows numpy's memory
    finally:
      ctx.destroy(linger=0)

  def decode_latest(self, video_sock, codec):
    """Decode every queued packet (H.264 frames depend on each other); return the newest frame.
    Each packet's meta (camera FPS, CPU, RAM) updates self.cam."""
    frames = []
    while video_sock.poll(0):
      _, meta, data = video_sock.recv_multipart()
      self.cam = parse_meta(meta)
      try:
        frames += codec.decode(av.packet.Packet(data))
      except av.error.InvalidDataError:
        pass  # normal until the first keyframe
    return frames[-1] if frames else None


class CameraWindow(QMainWindow):
  """Video on the left, a panel on the right, status and Quit below; talks to both backends.

  Subclasses implement build_side_panel, box_makers, active_mode, on_face_state,
  on_object_state and status_text.
  """
  def __init__(self, title, host=None):
    super().__init__()
    self.setWindowTitle(title)
    self.resize(1050, 620)

    self.video_view = self.create_video_view()
    self.status_label = QLabel("Starting...")
    quit_button = QPushButton("Quit")
    quit_button.clicked.connect(self.close)

    top = QHBoxLayout()
    top.addWidget(self.video_view, stretch=1)
    top.addWidget(self.build_side_panel())
    layout = QVBoxLayout()
    layout.addLayout(top, stretch=1)
    layout.addWidget(self.status_label)
    layout.addWidget(quit_button)
    central = QWidget()
    central.setLayout(layout)
    self.setCentralWidget(central)

    self.frame_count = 0
    self.fps_time = time.monotonic()
    self.font_cache = (0, None)  # (frame height, QFont)

    self.zmq_ctx = zmq.Context()
    self.cmd_socks = {}  # "face" / "object" -> PUSH socket, once the Pi is found

    self.video_thread = VideoThread(host, self.box_makers())
    self.video_thread.status.connect(self.status_label.setText)
    self.video_thread.host_found.connect(self.connect_commands)
    self.video_thread.frame_ready.connect(self.show_frame)
    self.video_thread.face_state.connect(self.on_face_state)
    self.video_thread.object_state.connect(self.on_object_state)
    self.video_thread.start()

  # --- for subclasses ---

  def build_side_panel(self):
    return QWidget()

  def box_makers(self):
    """{"face": fn, "object": fn}, see VideoThread."""
    no_boxes = lambda w, h, yolo, result: []  # noqa: E731
    return {"face": no_boxes, "object": no_boxes}

  def active_mode(self):
    """Which mode's boxes are drawn: "face" or "object"."""
    return "face"

  def on_face_state(self, state):
    pass

  def on_object_state(self, state):
    pass

  def status_text(self, display_fps, stats):
    return f"Display FPS: {display_fps:.1f}   |   Camera FPS: {stats['cam']:.1f}"

  def create_video_view(self):
    view = QLabel("Camera image will appear here")
    view.setAlignment(Qt.AlignCenter)
    view.setStyleSheet("background-color: black; color: white;")
    view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)  # else it grows every frame
    return view

  # --- commands to the backend ---

  def connect_commands(self, host):
    for mode, port in (("face", FACE_COMMAND_PORT), ("object", OBJECT_COMMAND_PORT)):
      sock = self.zmq_ctx.socket(zmq.PUSH)
      sock.setsockopt(zmq.LINGER, 0)     # don't hang on exit
      sock.setsockopt(zmq.IMMEDIATE, 1)  # no live backend: fail now, never queue for later
      sock.setsockopt(zmq.SNDHWM, 4)
      try:
        sock.connect(f"tcp://{host}:{port}")
      except zmq.ZMQError as e:
        sock.close()
        self.status_label.setText(f"Cannot reach the {mode} backend: {e}")
        continue
      self.cmd_socks[mode] = sock

  def send(self, mode, command):
    """Send a command to one backend. Returns False if it is not reachable."""
    sock = self.cmd_socks.get(mode)
    if sock is None:
      return False
    try:
      sock.send_json(command, flags=zmq.NOBLOCK)  # never freeze the GUI
    except zmq.Again:
      return False
    return True

  def send_face(self, **command):
    return self.send("face", command)

  def send_object(self, **command):
    return self.send("object", command)

  # --- video ---

  def show_frame(self, image, all_boxes, stats):
    pixmap = QPixmap.fromImage(image)
    boxes = all_boxes.get(self.active_mode(), [])
    if boxes:
      self.draw_boxes(pixmap, boxes)  # before scaling, so boxes match frame coordinates
    self.video_view.setPixmap(
      pixmap.scaled(self.video_view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    )
    self.update_status(stats)

  def label_font(self, height):
    if self.font_cache[0] != height:
      font = QFont()
      font.setPointSize(max(10, height // 40))
      font.setBold(True)
      self.font_cache = (height, font)
    return self.font_cache[1]

  def draw_boxes(self, pixmap, boxes):
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setFont(self.label_font(pixmap.height()))
    painter.setBrush(Qt.NoBrush)
    metrics = painter.fontMetrics()
    for x1, y1, x2, y2, text, color in boxes:
      painter.setPen(QPen(color, 2))
      painter.drawRect(x1, y1, x2 - x1, y2 - y1)
      if not text:
        continue
      tw, th = metrics.horizontalAdvance(text) + 8, metrics.height() + 4
      ty = y1 - th if y1 >= th else y1  # no room above: write inside the box
      painter.fillRect(x1, ty, tw, th, LABEL_BG)
      painter.setPen(color)
      painter.drawText(x1 + 4, ty + metrics.ascent() + 2, text)  # y is the baseline
    painter.end()

  def update_status(self, stats):
    self.frame_count += 1
    elapsed = time.monotonic() - self.fps_time
    if elapsed < 1.0:
      return
    self.status_label.setText(self.status_text(self.frame_count / elapsed, stats))
    self.frame_count = 0
    self.fps_time = time.monotonic()

  def closeEvent(self, event):
    self.video_thread.stop()
    self.zmq_ctx.destroy(linger=0)
    super().closeEvent(event)
