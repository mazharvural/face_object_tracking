import socket
from pathlib import Path

import run_backend as rb


def test_process_lists():
  assert rb.build_process_list("face") == ["camera_capture.py", "yolo_processing.py", "face_vectors.py"]
  assert rb.build_process_list("object") == ["camera_capture.py", "yolo_objects.py", "object_vectors.py"]
  assert rb.build_process_list("all") == [
    "camera_capture.py", "yolo_processing.py", "face_vectors.py", "yolo_objects.py", "object_vectors.py",
  ]


def test_every_listed_script_exists():
  root = Path(rb.__file__).parent
  assert all((root / s).is_file() for s in rb.build_process_list("all"))


def test_busy_ports_finds_a_bound_port():
  s = socket.socket()
  s.bind(("0.0.0.0", 0))
  s.listen()
  port = s.getsockname()[1]
  try:
    assert rb.busy_ports([port]) == [port]
  finally:
    s.close()
  assert rb.busy_ports([port]) == []


class FakeProc:
  def __init__(self, rc):
    self.rc = rc

  def poll(self):
    return self.rc


def test_a_crashed_child_is_reported_once():
  children = [("face_vectors.py", FakeProc(None)), ("object_vectors.py", FakeProc(1))]
  reported = set()
  assert rb.new_exits(children, reported) == [("object_vectors.py", 1)]
  assert rb.new_exits(children, reported) == []
