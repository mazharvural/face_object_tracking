"""The Face tab: registered people, and enrolling or deleting a person."""
from PySide6.QtCore import QRegularExpression, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import QGroupBox, QLabel, QLineEdit, QListWidget, QMessageBox, QProgressBar, QPushButton, QWidget

from common import vbox

# face_vectors.py is the authority on names; this only blocks characters it would reject.
NAME_MAX_LEN = 32
NAME_PATTERN = rf"[A-Za-z0-9_ -]{{1,{NAME_MAX_LEN}}}"


def clean_name(raw):
  return raw.strip().lower().replace(" ", "_")


class FacePanel(QWidget):
  enroll_changed = Signal(bool)  # an enrollment started (True) or ended (False)

  def __init__(self, send):
    """send(**command) sends a command to face_vectors.py and returns False if it is not reachable."""
    super().__init__()
    self.send = send
    self.state = {}  # the latest face_vectors message, {} = offline

    self.people_list = QListWidget()
    delete_button = QPushButton("Delete")
    delete_button.clicked.connect(self.delete_selected)
    self.people_box = QGroupBox("People")
    vbox(self.people_box, self.people_list, delete_button)

    self.name_edit = QLineEdit()
    self.name_edit.setPlaceholderText("Name")
    self.name_edit.setValidator(QRegularExpressionValidator(QRegularExpression(NAME_PATTERN)))
    self.name_edit.returnPressed.connect(self.toggle_enroll)
    self.enroll_button = QPushButton("Start enrollment")
    self.enroll_button.clicked.connect(self.toggle_enroll)
    self.enroll_progress = QProgressBar()
    self.enroll_progress.setFormat("%v / %m")
    self.message_label = QLabel("")
    self.message_label.setWordWrap(True)
    self.enroll_box = QGroupBox("Register a person")
    vbox(self.enroll_box, self.name_edit, self.enroll_button, self.enroll_progress, self.message_label)

    layout = vbox(self)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(self.people_box, stretch=1)
    layout.addWidget(self.enroll_box)
    self.handle_state({})  # locked until the backend's first message

  # --- buttons ---

  @property
  def enrolling(self):
    return bool(self.state.get("enroll", {}).get("on"))

  def send_or_warn(self, **command):
    if not self.send(**command):
      self.message_label.setText("Face backend is not reachable")

  def toggle_enroll(self):
    if self.enrolling:
      self.send_or_warn(cmd="cancel")
      return
    name = clean_name(self.name_edit.text())
    if not name:
      self.message_label.setText("Type a name first")
      return
    if name in self.state.get("people", []):
      answer = QMessageBox.question(self, "Overwrite?", f"'{name}' is already registered. Replace it?")
      if answer != QMessageBox.Yes:
        return
    self.send_or_warn(cmd="enroll", name=name)

  def delete_selected(self):
    item = self.people_list.currentItem()
    if item is None:
      self.message_label.setText("Select a person in the list first")
      return
    name = item.text()
    answer = QMessageBox.question(self, "Delete person", f"Delete '{name}'? This cannot be undone.")
    if answer == QMessageBox.Yes:
      self.send_or_warn(cmd="delete", name=name)

  # --- backend state ---

  def handle_state(self, state):
    """A new face_vectors message ({} = offline): update the list, buttons and progress."""
    was_online, was_enrolling = bool(self.state), self.enrolling
    self.state = state
    self.people_box.setEnabled(bool(state))
    self.enroll_box.setEnabled(bool(state))
    if was_enrolling != self.enrolling:
      self.enroll_changed.emit(self.enrolling)
    if not state:
      self.message_label.setText("Face backend offline (is face_vectors.py running?)")
      return
    if not was_online:
      self.message_label.setText("")
    self.refresh_people(sorted(state.get("people", [])))

    enroll = state.get("enroll", {})
    self.enroll_button.setText("Cancel" if self.enrolling else "Start enrollment")
    self.name_edit.setEnabled(not self.enrolling)
    self.enroll_progress.setMaximum(enroll.get("total") or 1)  # 0 would mean "busy" animation
    self.enroll_progress.setValue(enroll.get("count", 0) if self.enrolling else 0)
    if enroll.get("msg"):
      self.message_label.setText(enroll["msg"])
    if was_enrolling and not self.enrolling and enroll.get("result") == "saved":
      self.name_edit.clear()

  def refresh_people(self, people):
    """Rebuild the list only when it changed, so the selection survives."""
    shown = [self.people_list.item(i).text() for i in range(self.people_list.count())]
    if people == shown:
      return
    item = self.people_list.currentItem()
    selected = item.text() if item else None
    self.people_list.clear()
    self.people_list.addItems(people)
    if selected in people:
      self.people_list.setCurrentRow(people.index(selected))

  def status_text(self):
    if not self.state:
      return "Face: offline"
    return f"Face FPS: {self.state.get('fps', 0):.1f}   |   Threshold: {self.state.get('threshold', 0):.2f}"
