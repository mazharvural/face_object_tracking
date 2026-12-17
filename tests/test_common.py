from common import StreamState, VideoThread, parse_meta


def fake_boxes(name):
  """A make_boxes stand-in that just reports what it was given."""
  return lambda w, h, yolo, result: [(name, w, h, yolo, result)]


def make_thread(qapp):
  return VideoThread("127.0.0.1", {"face": fake_boxes("face"), "object": fake_boxes("object")})


def test_frame_output_passes_fresh_messages_per_mode(qapp):
  t = make_thread(qapp)
  t.streams["face_yolo"].update({"fps": 8}, now=10.0)
  t.streams["face_result"].update({"faces": []}, now=10.0)
  t.streams["object_yolo"].update({"fps": 25}, now=10.0)
  t.streams["object_result"].update({"objects": []}, now=10.0)
  boxes, _ = t.frame_output(640, 480, now=10.2)
  assert boxes["face"] == [("face", 640, 480, {"fps": 8}, {"faces": []})]
  assert boxes["object"] == [("object", 640, 480, {"fps": 25}, {"objects": []})]


def test_frame_output_old_yolo_is_none_and_silent_result_is_empty(qapp):
  t = make_thread(qapp)
  t.streams["face_yolo"].update({"fps": 8}, now=10.0)      # 0.6 s old at 10.6: too old to draw
  t.streams["face_result"].update({"faces": []}, now=10.0)  # 0.6 s: still within SILENT_AFTER
  boxes, _ = t.frame_output(640, 480, now=10.6)
  assert boxes["face"] == [("face", 640, 480, None, {"faces": []})]
  assert boxes["object"] == [("object", 640, 480, None, {})]


def record(signal):
  got = []
  signal.connect(got.append)
  return got


def test_result_message_is_sent_to_its_own_panel(qapp):
  t = make_thread(qapp)
  face, obj = record(t.face_state), record(t.object_state)
  t.store("face_result", {"people": ["bob"]}, now=10.0)
  t.store("object_yolo", {"boxes": []}, now=10.0)  # YOLO messages are not panel states
  assert face == [{"people": ["bob"]}] and obj == []


def test_silent_backend_is_reported_offline_once(qapp):
  t = make_thread(qapp)
  face, obj = record(t.face_state), record(t.object_state)
  t.store("face_result", {"people": []}, now=10.0)
  t.store("object_result", {"records": {}}, now=10.8)
  t.check_silent(now=11.2)  # face silent 1.2 s, object only 0.4 s
  t.check_silent(now=11.3)
  assert face == [{"people": []}, {}]
  assert obj == [{"records": {}}]


def test_frame_output_stats(qapp):
  t = make_thread(qapp)
  t.cam = {"fps": 15.0, "cpu": 40.0, "ram": 60.0}
  t.streams["face_yolo"].update({"fps": 8}, now=10.0)
  t.streams["object_yolo"].update({"fps": 25}, now=10.0)
  _, stats = t.frame_output(640, 480, now=10.2)
  assert stats == {"cam": 15.0, "cpu": 40.0, "ram": 60.0, "face_yolo": 8.0, "object_yolo": 25.0}


def test_stream_state_is_fresh_then_stale():
  s = StreamState()
  s.update({"a": 1}, now=10.0)
  assert s.current(10.4, 0.5) == {"a": 1}
  assert s.current(10.6, 0.5) is None


def test_stream_state_starts_empty():
  assert StreamState().current(0.0, 0.5) is None


def test_face_and_object_go_stale_on_their_own():
  face, obj = StreamState(), StreamState()
  face.update({"f": 1}, now=10.0)
  obj.update({"o": 1}, now=10.4)
  assert face.current(10.6, 0.5) is None
  assert obj.current(10.6, 0.5) == {"o": 1}


def test_parse_meta_reads_fps_cpu_ram():
  assert parse_meta(b'{"fps": 15, "cpu": 40.5, "ram": 61}') == {"fps": 15.0, "cpu": 40.5, "ram": 61.0}


def test_parse_meta_survives_garbage():
  assert parse_meta(b"garbage") == {"fps": 0.0, "cpu": 0.0, "ram": 0.0}


def test_parse_meta_fills_missing_fields():
  assert parse_meta(b'{"fps": 12}') == {"fps": 12.0, "cpu": 0.0, "ram": 0.0}
