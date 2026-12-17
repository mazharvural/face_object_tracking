import time

import pytest
import zmq

from common import CameraWindow
from ports import FACE_COMMAND_PORT, OBJECT_COMMAND_PORT


@pytest.fixture
def backends():
  """Two fake backends: PULL sockets on the face and object command ports."""
  ctx = zmq.Context()
  socks = {}
  for name, port in (("face", FACE_COMMAND_PORT), ("object", OBJECT_COMMAND_PORT)):
    s = ctx.socket(zmq.PULL)
    s.bind(f"tcp://127.0.0.1:{port}")
    socks[name] = s
  yield socks
  ctx.destroy(linger=0)


@pytest.fixture
def window(qapp):
  w = CameraWindow("test", host="127.0.0.1")
  yield w
  w.close()


def receive(sock):
  return sock.recv_json() if sock.poll(1000) else None


def test_commands_go_to_their_own_backend(window, backends):
  window.connect_commands("127.0.0.1")
  time.sleep(0.2)  # let both PUSH sockets finish connecting
  window.send_face(cmd="enroll", name="ali")
  window.send_object(cmd="delete", name="cup")
  assert receive(backends["face"]) == {"cmd": "enroll", "name": "ali"}
  assert receive(backends["object"]) == {"cmd": "delete", "name": "cup"}
  assert not backends["face"].poll(100)


def test_sending_before_connecting_does_nothing(window):
  window.send_face(cmd="cancel")
  window.send_object(cmd="cancel")
