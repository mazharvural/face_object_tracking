import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage

from combined_gui import MainWindow, status_line, tab_title

FACE, OBJECT = 0, 1  # tab indexes


@pytest.fixture
def window(qapp):
  w = MainWindow(host="127.0.0.1")
  yield w
  w.close()  # stops the network thread


def video_frame():
  image = QImage(640, 480, QImage.Format_RGB888)
  image.fill(Qt.gray)
  return image


def test_window_opens_on_the_face_tab(window):
  assert [window.tabs.tabText(i) for i in range(2)] == ["Face", "Object"]
  assert window.tabs.currentIndex() == FACE and window.active_mode() == "face"
  window.tabs.setCurrentIndex(OBJECT)
  assert window.active_mode() == "object"


def test_silent_object_backend_shows_in_the_status_line(window):
  window.on_face_state({"people": [], "enroll": {}})
  window.on_object_state({})
  stats = {"cam": 15.0, "cpu": 50.0, "ram": 40.0, "face_yolo": 8.0, "object_yolo": 0.0}
  assert "Face ✓ · Object ✗" in window.status_text(14.0, stats)


def test_switching_to_face_cancels_an_object_selection(window):
  window.on_object_state({"records": {}, "enroll": {}})
  window.last_frame = video_frame()
  window.tabs.setCurrentIndex(OBJECT)
  window.object_panel.name_edit.setText("cup")
  window.object_panel.toggle_select()
  window.object_panel.candidates = [(10, 10, 60, 60)]
  window.object_panel.pick_at(QPoint(30, 30))
  window.tabs.setCurrentIndex(FACE)
  assert not window.video_view.selecting
  assert window.object_panel.picked is None


def test_face_enrollment_finishing_on_the_object_tab_resets_the_face_title(window):
  window.tabs.setCurrentIndex(OBJECT)
  window.on_face_state({"people": [], "enroll": {"on": True, "count": 3, "total": 30}})
  assert window.tabs.tabText(FACE) == "Face (enrolling…)"
  window.on_face_state({"people": ["ali"], "enroll": {"on": False, "result": "saved"}})
  assert window.tabs.tabText(FACE) == "Face"

STATS = {"cam": 15.0, "cpu": 62.4, "ram": 48.0, "face_yolo": 7.94, "object_yolo": 25.0}


def test_tab_title_shows_a_running_enrollment():
  assert tab_title("Face", False) == "Face"
  assert tab_title("Object", True) == "Object (enrolling…)"


def test_status_line_uses_the_active_modes_yolo_fps():
  line = status_line(14.0, STATS, "face", True, True, "Face FPS: 7.0   |   Threshold: 0.65")
  assert line == ("Display FPS: 14.0   |   Camera FPS: 15.0   |   YOLO FPS: 7.9   |   CPU: 62%   |   RAM: 48%"
                  "   |   Face ✓ · Object ✓   |   Face FPS: 7.0   |   Threshold: 0.65")
  assert "YOLO FPS: 25.0" in status_line(14.0, STATS, "object", True, True, "")


def test_status_line_marks_a_silent_backend():
  assert "Face ✓ · Object ✗" in status_line(14.0, STATS, "face", True, False, "")
  assert "Face ✗ · Object ✓" in status_line(14.0, STATS, "object", False, True, "")
