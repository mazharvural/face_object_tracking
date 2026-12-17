import ports


def test_values_match_spec():
  assert (ports.FACE_YOLO_PORT, ports.FACE_RESULT_PORT, ports.FACE_COMMAND_PORT) == (9998, 9996, 9995)
  assert (ports.OBJECT_YOLO_PORT, ports.OBJECT_RESULT_PORT, ports.OBJECT_COMMAND_PORT) == (9994, 9992, 9991)
  assert ports.VIDEO_PORT == 9999 and ports.BEACON_PORT == 5005


def test_tcp_ports_unique():
  assert len(set(ports.TCP_PORTS)) == len(ports.TCP_PORTS) == 7
