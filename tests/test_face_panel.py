import pytest

from face_panel import FacePanel


class FakeBackend:
  """Stands in for CameraWindow.send_face: records commands, can pretend to be unreachable."""

  def __init__(self):
    self.sent = []
    self.reachable = True

  def __call__(self, **command):
    self.sent.append(command)
    return self.reachable


@pytest.fixture
def backend():
  return FakeBackend()


@pytest.fixture
def panel(qapp, backend):
  p = FacePanel(backend)
  p.handle_state({"people": [], "enroll": {}})  # online, nobody registered
  return p


def rows(panel):
  return [panel.people_list.item(i).text() for i in range(panel.people_list.count())]


def test_offline_backend_locks_the_panel(qapp, backend):
  p = FacePanel(backend)
  p.handle_state({})
  assert not p.people_box.isEnabled() and not p.enroll_box.isEnabled()
  assert p.message_label.text() == "Face backend offline (is face_vectors.py running?)"


def test_people_are_listed_sorted(panel):
  panel.handle_state({"people": ["alice", "bob"], "enroll": {}})
  assert rows(panel) == ["alice", "bob"]


def test_enroll_needs_a_name(panel, backend):
  panel.toggle_enroll()
  assert backend.sent == []
  assert panel.message_label.text() == "Type a name first"


def test_enroll_sends_the_cleaned_name(panel, backend):
  panel.name_edit.setText(" Ali Veli ")
  panel.toggle_enroll()
  assert backend.sent == [{"cmd": "enroll", "name": "ali_veli"}]


def test_unreachable_backend_is_shown(panel, backend):
  backend.reachable = False
  panel.name_edit.setText("ali")
  panel.toggle_enroll()
  assert panel.message_label.text() == "Face backend is not reachable"


def test_finished_enrollment_clears_the_name_and_signals(panel):
  changes = []
  panel.enroll_changed.connect(changes.append)
  panel.name_edit.setText("ali")
  panel.handle_state({"people": [], "enroll": {"on": True, "count": 5, "total": 30}})
  panel.handle_state({"people": ["ali"], "enroll": {"on": False, "result": "saved"}})
  assert changes == [True, False]
  assert panel.name_edit.text() == ""


def test_status_text(qapp, backend):
  p = FacePanel(backend)
  assert p.status_text() == "Face: offline"
  p.handle_state({"people": [], "enroll": {}, "fps": 7.94, "threshold": 0.65})
  assert p.status_text() == "Face FPS: 7.9   |   Threshold: 0.65"


def test_panel_starts_locked_until_the_backend_speaks(qapp, backend):
  p = FacePanel(backend)
  assert not p.people_box.isEnabled() and not p.enroll_box.isEnabled()
  assert p.message_label.text() == "Face backend offline (is face_vectors.py running?)"
