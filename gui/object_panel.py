"""The Object tab: registered objects, selecting one on the video (click a candidate or drag), enrolling.

The box helpers run on the network thread (see VideoThread); the panel itself on the GUI thread.
"""
import base64

from PySide6.QtCore import QBuffer, QIODevice, QRect, QRegularExpression, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
  QGroupBox, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QWidget,
)

from box_match import match_boxes, pick_candidate, scale_box
from boxes import CYAN, GREEN, ORANGE
from common import vbox

JPEG_QUALITY = 90

# object_vectors.py is the authority on names; this only blocks characters it would reject.
NAME_MAX_LEN = 32
NAME_PATTERN = rf"[A-Za-z0-9_ -]{{1,{NAME_MAX_LEN}}}"

IGNORE = {"person", "car", "bus"}  # YOLO classes object_vectors never names (same set as object_vectors.py)

CANDIDATE_CONF = 0.25  # YOLO confidence needed for a box to be offered for selection


def clean_name(raw):
  return raw.strip().lower().replace(" ", "_")


def fast_boxes(w, h, yolo, result, selecting=False, picked=None):
  """Boxes to draw on a w x h video frame. Names come from object_vectors (~13 FPS); each named
  object carries the track id of its YOLO box and is drawn at the newest box with that id (detected
  or predicted, 25-30 FPS). An object with no id (found by search) is drawn at its own box. Only
  registered objects are drawn (no YOLO-only or "Unknown" boxes). yolo is None when YOLO is silent.
  While selecting, every candidate box is added in orange; picked (a box) is drawn labelled "selected"
  at the candidate it now matches, or at its own place if none does."""
  boxes = named_boxes(w, h, yolo, result)
  if selecting:
    boxes += selection_boxes(candidate_boxes(w, h, yolo), picked)
  return boxes


def named_boxes(w, h, yolo, result):
  if not result.get("width"):
    return []
  sx, sy = w / result["width"], h / result["height"]
  by_id = {}
  if yolo:
    ysx, ysy = w / yolo["width"], h / yolo["height"]
    names = yolo.get("names") or [""] * len(yolo.get("boxes", []))
    for (x1, y1, x2, y2), tid, name in zip(yolo.get("boxes", []), yolo.get("ids", []), names):
      if name in IGNORE:
        continue  # a hand or person box never carries a registered object's name
      by_id[tid] = scale_box((x1, y1, x2, y2), ysx, ysy)
  boxes = []
  for obj in result.get("objects", []):
    if obj["label"] == "Unknown":
      continue
    if obj.get("id") is None:
      box = scale_box(obj["box"], sx, sy)
    else:
      box = by_id.get(obj["id"])
      if box is None:
        continue  # its YOLO track is gone (or YOLO is silent)
    boxes.append((int(box[0]), int(box[1]), int(box[2]), int(box[3]), f"{obj['label']} {obj['score']:.2f}", GREEN))
  target = result.get("enroll", {}).get("target")
  if target:
    boxes.append((*map(int, scale_box(target, sx, sy)), "target", CYAN))
  return boxes


def selection_boxes(candidates, picked):
  """Orange candidate boxes; the picked one is labelled "selected" and drawn once."""
  match = match_boxes([picked], candidates)[0] if picked else None
  boxes = [(*map(int, c), "selected" if i == match else "", ORANGE) for i, c in enumerate(candidates)]
  if picked and match is None:
    boxes.append((*map(int, picked), "selected", ORANGE))
  return boxes


def candidate_boxes(w, h, yolo):
  """YOLO boxes scaled to a w x h frame as (x1, y1, x2, y2), the ones a click can select.
  Skips IGNORE classes, predicted boxes and low confidence; a missing confs counts as 1.0."""
  if not yolo:
    return []
  sx, sy = w / yolo["width"], h / yolo["height"]
  boxes = yolo.get("boxes", [])
  confs = yolo.get("confs") or [1.0] * len(boxes)
  predicted = yolo.get("predicted") or [False] * len(boxes)
  return [scale_box(b, sx, sy) for b, name, conf, pred in zip(boxes, yolo.get("names", []), confs, predicted)
          if name not in IGNORE and conf >= CANDIDATE_CONF and not pred]


def to_jpeg_base64(image):
  buffer = QBuffer()
  buffer.open(QIODevice.WriteOnly)
  image.save(buffer, "JPEG", JPEG_QUALITY)
  return base64.b64encode(bytes(buffer.data())).decode("ascii")


class ObjectPanel(QWidget):
  enroll_changed = Signal(bool)  # an enrollment started (True) or ended (False)

  def __init__(self, send, video_view, last_image):
    """send(**command) sends to object_vectors.py (False = not reachable); video_view is the shared
    VideoView; last_image() returns the newest video frame (QImage) or None."""
    super().__init__()
    self.send = send
    self.video_view = video_view
    self.last_image = last_image
    self.state = {}  # the latest object_vectors message, {} = offline
    self.selection_image = None  # the frame on screen when the box was drawn or clicked
    self.picked = None  # candidate box (frame coordinates) the user clicked; None = no click-pick
    self.candidates = []  # clickable YOLO boxes; written by the network thread

    self.objects_list = QListWidget()
    self.objects_list.itemClicked.connect(lambda item: self.name_edit.setText(item.data(Qt.UserRole)))
    delete_button = QPushButton("Delete")
    delete_button.clicked.connect(self.delete_selected)
    self.objects_box = QGroupBox("Objects")
    vbox(self.objects_box, self.objects_list, delete_button)

    self.name_edit = QLineEdit()
    self.name_edit.setPlaceholderText("Name")
    self.name_edit.setValidator(QRegularExpressionValidator(QRegularExpression(NAME_PATTERN)))
    self.name_edit.returnPressed.connect(self.toggle_select)
    self.select_button = QPushButton("Select object")
    self.select_button.clicked.connect(self.toggle_select)
    self.enroll_progress = QProgressBar()
    self.enroll_progress.setFormat("%v / %m")
    self.message_label = QLabel("")
    self.message_label.setWordWrap(True)
    self.register_box = QGroupBox("Register an object")
    vbox(self.register_box, self.name_edit, self.select_button, self.enroll_progress, self.message_label)

    layout = vbox(self)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(self.objects_box, stretch=1)
    layout.addWidget(self.register_box)

    self.video_view.confirmed.connect(self.use_selection)
    self.video_view.cancelled.connect(self.cancel_selection)
    self.video_view.released.connect(self.keep_selection_frame)
    self.video_view.clicked.connect(self.pick_at)
    self.handle_state({})  # locked until the backend's first message

  # --- buttons ---

  @property
  def enrolling(self):
    return bool(self.state.get("enroll", {}).get("on"))

  def send_or_warn(self, **command):
    if not self.send(**command):
      self.message_label.setText("Object backend is not reachable")

  def toggle_select(self):
    if self.enrolling:
      self.send_or_warn(cmd="cancel")
    elif self.video_view.selecting:
      self.use_selection()
    else:
      self.start_selection()

  def delete_selected(self):
    item = self.objects_list.currentItem()
    if item is None:
      self.message_label.setText("Select an object in the list first")
      return
    name = item.data(Qt.UserRole)
    answer = QMessageBox.question(self, "Delete object", f"Delete '{name}'? This cannot be undone.")
    if answer == QMessageBox.Yes:
      self.send_or_warn(cmd="delete", name=name)

  def update_controls(self):
    selecting = self.video_view.selecting
    self.select_button.setText("Cancel" if self.enrolling else "Use selection" if selecting else "Select object")
    self.name_edit.setEnabled(not self.enrolling and not selecting)

  # --- selecting an object on the video ---

  def start_selection(self):
    name = clean_name(self.name_edit.text())
    if not name:
      self.message_label.setText("Type a name first")
      return
    image = self.last_image()
    if image is None:
      self.message_label.setText("No video yet")
      return
    if name in self.state.get("records", {}):
      answer = QMessageBox.question(self, "Add views?", f"'{name}' is already registered. Add views to it?")
      if answer != QMessageBox.Yes:
        return
    self.selection_image = None
    self.video_view.start_selection(image.width(), image.height())
    self.update_controls()
    self.message_label.setText("Click an object's box, or drag a box around it.\nEnter = use, Esc = cancel")

  def keep_selection_frame(self):
    """The box was drawn on the frame on screen now; crop from it, not from a later frame."""
    self.picked = None  # a drag replaces a click-pick
    self.selection_image = self.last_image()

  def pick_at(self, point):
    i = pick_candidate((point.x(), point.y()), self.candidates)
    if i is None:
      self.picked = None
      self.message_label.setText("No box there. Click a box, or drag one")
      return
    self.picked = self.candidates[i]
    self.selection_image = self.last_image()
    self.message_label.setText("Selected. Enter = use, Esc = cancel")

  def use_selection(self):
    if self.selection_image is None:
      self.message_label.setText("Click an object's box, or drag a box around it")
      return
    from_yolo = self.picked is not None
    if from_yolo:
      x1, y1, x2, y2 = (int(v) for v in self.picked)
      rect = QRect(x1, y1, x2 - x1, y2 - y1)
    else:
      rect = self.video_view.selection()
    if rect is None:
      self.message_label.setText("Selection too small, drag a bigger box")
      return
    crop = self.selection_image.copy(rect)
    box = [rect.left(), rect.top(), rect.left() + rect.width(), rect.top() + rect.height()]
    name = clean_name(self.name_edit.text())
    self.end_selection()
    self.message_label.setText("Starting enrollment...")
    self.send_or_warn(cmd="select", name=name, crop=to_jpeg_base64(crop), box=box, from_yolo=from_yolo)

  def cancel_selection(self):
    self.end_selection()
    self.message_label.setText("Selection cancelled")

  def end_selection(self):
    self.picked = None
    self.video_view.stop_selection()
    self.update_controls()

  def make_boxes(self, w, h, yolo, result):
    """Named boxes at their track id's YOLO box (see fast_boxes). Runs on the network thread only."""
    selecting = self.video_view.selecting
    self.candidates = candidate_boxes(w, h, yolo) if selecting else []
    return fast_boxes(w, h, yolo, result, selecting, self.picked)

  # --- backend state ---

  def handle_state(self, state):
    """A new object_vectors message ({} = offline): update the list, buttons and progress."""
    was_online, was_enrolling = bool(self.state), self.enrolling
    old_msg = self.state.get("enroll", {}).get("msg")
    self.state = state
    self.objects_box.setEnabled(bool(state))
    self.register_box.setEnabled(bool(state))
    if was_enrolling != self.enrolling:
      self.enroll_changed.emit(self.enrolling)
    if not state:
      self.message_label.setText("Object backend offline (is object_vectors.py running?)")
      return
    if not was_online:
      self.message_label.setText("Object backend online")

    self.refresh_records(state.get("records", {}))
    enroll = state.get("enroll", {})
    self.enroll_progress.setMaximum(enroll.get("total") or 1)  # 0 would mean "busy" animation
    self.enroll_progress.setValue(enroll.get("count", 0) if self.enrolling else 0)
    if enroll.get("msg") and enroll.get("msg") != old_msg and not self.video_view.selecting:
      self.message_label.setText(enroll["msg"])  # only new messages, so local hints are not overwritten
    if was_enrolling and not self.enrolling and enroll.get("result") == "saved":
      self.name_edit.clear()
    self.update_controls()

  def refresh_records(self, records):
    """Rebuild the list only when it changed, so the selection survives."""
    rows = [(name, f"{name} ({records[name]})") for name in sorted(records)]
    shown = [self.objects_list.item(i).text() for i in range(self.objects_list.count())]
    if [text for _, text in rows] == shown:
      return
    item = self.objects_list.currentItem()
    selected = item.data(Qt.UserRole) if item else None
    self.objects_list.clear()
    for name, text in rows:
      new_item = QListWidgetItem(text)
      new_item.setData(Qt.UserRole, name)  # the plain name, for Delete
      self.objects_list.addItem(new_item)
      if name == selected:
        self.objects_list.setCurrentItem(new_item)

  def status_text(self):
    if not self.state:
      return "Objects: offline"
    return f"Object FPS: {self.state.get('fps', 0):.1f}   |   Threshold: {self.state.get('threshold', 0):.2f}"
