import os

IO_CPUS = {2, 3}  # little cores, next to the camera on 0-1
YOLO_CPUS = {2, 4, 5}  # shared by both YOLOs: two big cores + spare little core 2

def pin(cpus):
  try:
    os.sched_setaffinity(0, cpus)
  except OSError:
    pass

pin(IO_CPUS)
import zmq

from ports import FACE_YOLO_PORT, YOLO_IPC

YOLO_W, YOLO_H = 160, 120
FRAME_BYTES = YOLO_W * YOLO_H * 3

context = zmq.Context()
frame_socket = context.socket(zmq.SUB)
frame_socket.setsockopt(zmq.CONFLATE, 1)
frame_socket.setsockopt(zmq.SUBSCRIBE, b"")
frame_socket.setsockopt(zmq.RCVTIMEO, 3000)
frame_socket.connect(YOLO_IPC)

yolo_socket = context.socket(zmq.PUB)
yolo_socket.bind(f"tcp://0.0.0.0:{FACE_YOLO_PORT}")

pin(YOLO_CPUS)
import time
import numpy as np
import torch
import ncnn

NCNN_THREADS = 1

class _ThreadedNet(ncnn.Net):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.opt.num_threads = NCNN_THREADS
ncnn.Net = _ThreadedNet

from ultralytics import YOLO

torch.set_num_threads(1)
model = YOLO("yolov8n-face_ncnn_model", task="detect")

frame_count_yolo = 0
start_time = time.time()
fps = 0
connected = False
try:
  while True:
    try:
      data = frame_socket.recv()
    except zmq.Again:
      connected = False
      continue
    if not connected:
      print("Connected", flush=True)
      connected = True
    if len(data) != 8 + FRAME_BYTES:
      continue

    frame_id = int.from_bytes(data[:8], "little")
    frame_np = np.frombuffer(data, dtype=np.uint8, offset=8).reshape(YOLO_H, YOLO_W, 3).copy()
    result = model(frame_np, imgsz=160, conf=0.4, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy().tolist()

    frame_count_yolo += 1
    elapsed = time.time() - start_time
    if elapsed >= 1.0:
      fps = frame_count_yolo / elapsed
      frame_count_yolo = 0
      start_time = time.time()

    yolo_socket.send_json({
      "width": YOLO_W,
      "height": YOLO_H,
      "boxes": boxes,
      "frame_id": frame_id,
      "fps": round(fps, 2),
    })
except KeyboardInterrupt:
  pass
finally:
  yolo_socket.close()
  frame_socket.close()
  context.term()
