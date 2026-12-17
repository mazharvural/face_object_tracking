"""The backend scripts open sockets at import time, so they are checked as text."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["camera_capture.py", "yolo_processing.py", "face_vectors.py", "yolo_objects.py", "object_vectors.py"]


def src(name):
  return (ROOT / name).read_text()


def test_no_hardcoded_ports_or_ipc():
  for name in SCRIPTS:
    code = src(name)
    assert not re.search(r'["\']tcp://[^"\']*:\d{4}', code), name
    assert "ipc:///tmp" not in code, name
    assert "from ports import" in code, name


def test_yolos_and_embedders_share_core_pools():
  """Camera on little cores 0-1; each pool gets one spare little core (2 or 3) next to two big ones."""
  assert re.search(r"os\.sched_setaffinity\(0, \{0, 1\}\)", src("camera_capture.py"))
  cores = {
    "yolo_processing.py": r"YOLO_CPUS = \{2, 4, 5\}",
    "yolo_objects.py": r"YOLO_CPUS = \{2, 4, 5\}",
    "face_vectors.py": r"FACE_CPUS = \{3, 6, 7\}",
    "object_vectors.py": r"VEC_CPUS = \{3, 6, 7\}",
  }
  for name, pattern in cores.items():
    assert re.search(pattern, src(name)), name
    assert re.search(r"NCNN_THREADS = 1\b", src(name)), name


def test_no_turkish_comments():
  helpers = ["tracker.py", "yolo_raw.py", "box_match.py", "enroll_chain.py", "id_names.py"]
  for name in SCRIPTS + helpers + ["export_detector.py", "export_embedder.py"]:
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]|cekirdek|sayisi", src(name)), name
    # the copied files write Turkish without special letters, so also look for common words
    assert not re.search(r"\b(ayni|olmali|icin|ile|bu|degil|sadece|gibi|olan|kutu|kutular|diger|calistirilir)\b",
                         src(name), re.IGNORECASE), name
