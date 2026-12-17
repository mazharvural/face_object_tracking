"""Network ports and ipc paths shared by every backend script and the GUI.

Face and object pipelines run at the same time, so each has its own ports.
"""

# Discovery: camera_capture.py broadcasts this so the GUI can find the Orange Pi
BEACON_PORT = 5005
BEACON_MESSAGE = b"orange-cam"

# camera_capture.py: H.264 video to the GUI, raw frames to both pipelines
VIDEO_PORT = 9999
YOLO_IPC = "ipc:///tmp/orange_cam_yolo"  # small frames for the YOLO scripts
FULL_IPC = "ipc:///tmp/orange_cam_full"  # full frames for the *_vectors scripts

# Face pipeline (same ports as face_save)
FACE_YOLO_PORT = 9998     # yolo_processing.py -> boxes
FACE_RESULT_PORT = 9996   # face_vectors.py -> names
FACE_COMMAND_PORT = 9995  # GUI -> face_vectors.py

# Object pipeline
OBJECT_YOLO_PORT = 9994     # yolo_objects.py -> boxes
OBJECT_RESULT_PORT = 9992   # object_vectors.py -> labels
OBJECT_COMMAND_PORT = 9991  # GUI -> object_vectors.py

TCP_PORTS = (
  VIDEO_PORT,
  FACE_YOLO_PORT, FACE_RESULT_PORT, FACE_COMMAND_PORT,
  OBJECT_YOLO_PORT, OBJECT_RESULT_PORT, OBJECT_COMMAND_PORT,
)
