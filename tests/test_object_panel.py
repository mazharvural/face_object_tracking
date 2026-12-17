import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage

from object_panel import ObjectPanel
from video_view import VideoView


class FakeBackend:
  """Stands in for CameraWindow.send_object: records commands, can pretend to be unreachable."""

  def __init__(self):
    self.sent = []
    self.reachable = True

  def __call__(self, **command):
    self.sent.append(command)
    return self.reachable


class Frames:
  """Stands in for the window's newest video frame."""

  def __init__(self):
    self.image = None

  def __call__(self):
    return self.image


@pytest.fixture
def backend():
  return FakeBackend()


@pytest.fixture
def frames():
  return Frames()


@pytest.fixture
def panel(qapp, backend, frames):
  p = ObjectPanel(backend, VideoView(), frames)
  p.handle_state({"records": {}, "enroll": {}})  # online, nothing registered
  return p


def video_frame():
  image = QImage(640, 480, QImage.Format_RGB888)
  image.fill(Qt.gray)
  return image


def test_offline_backend_locks_the_panel(qapp, backend, frames):
  p = ObjectPanel(backend, VideoView(), frames)
  p.handle_state({})
  assert not p.objects_box.isEnabled() and not p.register_box.isEnabled()
  assert p.message_label.text() == "Object backend offline (is object_vectors.py running?)"


def test_records_show_name_and_sample_count(panel):
  panel.handle_state({"records": {"remote": 80, "cup": 120}, "enroll": {}})
  items = [panel.objects_list.item(i) for i in range(panel.objects_list.count())]
  assert [i.text() for i in items] == ["cup (120)", "remote (80)"]
  assert items[0].data(Qt.UserRole) == "cup"


def test_select_needs_a_name_then_a_frame(panel):
  panel.toggle_select()
  assert panel.message_label.text() == "Type a name first"
  panel.name_edit.setText("cup")
  panel.toggle_select()
  assert panel.message_label.text() == "No video yet"
  assert not panel.video_view.selecting


def test_selection_starts_and_cancels(panel, frames):
  frames.image = video_frame()
  panel.name_edit.setText("cup")
  panel.toggle_select()
  assert panel.video_view.selecting
  assert panel.select_button.text() == "Use selection" and not panel.name_edit.isEnabled()
  panel.cancel_selection()
  assert not panel.video_view.selecting and panel.picked is None
  assert panel.message_label.text() == "Selection cancelled"


def test_clicked_candidate_is_sent_as_a_yolo_selection(panel, backend, frames):
  frames.image = video_frame()
  panel.name_edit.setText("Cup")
  panel.toggle_select()
  panel.candidates = [(10, 10, 60, 60)]  # what make_boxes found on the network thread
  panel.pick_at(QPoint(30, 30))
  panel.use_selection()
  (command,) = backend.sent
  assert command["cmd"] == "select" and command["name"] == "cup"
  assert command["box"] == [10, 10, 60, 60] and command["from_yolo"] is True
  assert isinstance(command["crop"], str) and command["crop"]
  assert not panel.video_view.selecting


def test_click_beside_every_box_picks_nothing(panel, frames):
  frames.image = video_frame()
  panel.name_edit.setText("cup")
  panel.toggle_select()
  panel.candidates = [(10, 10, 60, 60)]
  panel.pick_at(QPoint(300, 300))
  assert panel.picked is None
  assert panel.message_label.text() == "No box there. Click a box, or drag one"


def test_unreachable_backend_is_shown(panel, backend):
  backend.reachable = False
  panel.handle_state({"records": {"cup": 120}, "enroll": {}})
  panel.objects_list.setCurrentRow(0)
  panel.send_or_warn(cmd="delete", name="cup")
  assert panel.message_label.text() == "Object backend is not reachable"


def test_finished_enrollment_clears_the_name_and_signals(panel):
  changes = []
  panel.enroll_changed.connect(changes.append)
  panel.name_edit.setText("cup")
  panel.handle_state({"records": {}, "enroll": {"on": True, "count": 5, "total": 60}})
  assert panel.select_button.text() == "Cancel"
  panel.handle_state({"records": {"cup": 60}, "enroll": {"on": False, "result": "saved"}})
  assert changes == [True, False]
  assert panel.name_edit.text() == ""


def test_make_boxes_offers_candidates_only_while_selecting(panel, frames):
  yolo = {"width": 160, "height": 120, "boxes": [[10, 10, 40, 40]], "names": ["cup"], "ids": [1],
          "confs": [0.9]}
  panel.make_boxes(640, 480, yolo, {})
  assert panel.candidates == []
  frames.image = video_frame()
  panel.name_edit.setText("cup")
  panel.toggle_select()
  panel.make_boxes(640, 480, yolo, {})
  assert len(panel.candidates) == 1


def test_status_text(qapp, backend, frames):
  p = ObjectPanel(backend, VideoView(), frames)
  assert p.status_text() == "Objects: offline"
  p.handle_state({"records": {}, "enroll": {}, "fps": 12.96, "threshold": 0.7})
  assert p.status_text() == "Object FPS: 13.0   |   Threshold: 0.70"


def test_panel_starts_locked_until_the_backend_speaks(qapp, backend, frames):
  p = ObjectPanel(backend, VideoView(), frames)
  assert not p.objects_box.isEnabled() and not p.register_box.isEnabled()
  assert p.message_label.text() == "Object backend offline (is object_vectors.py running?)"
