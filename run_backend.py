"""Starts the combined Orange Pi backend (camera + face + object pipelines) in one terminal.

Usage:
  python3 run_backend.py               # start capture + face + object pipelines
  python3 run_backend.py --only face   # start capture + face pipeline only
  python3 run_backend.py --only object # start capture + object pipeline only

Press Ctrl+C to cleanly stop all child processes.
"""
import argparse
import os
import signal
import socket
import subprocess
import sys
import time

from ports import TCP_PORTS

HERE = os.path.dirname(os.path.abspath(__file__))


def build_process_list(mode: str) -> list[str]:
  procs = ["camera_capture.py"]
  if mode in ("all", "face"):
    procs += ["yolo_processing.py", "face_vectors.py"]
  if mode in ("all", "object"):
    procs += ["yolo_objects.py", "object_vectors.py"]
  return procs


OLD_SERVICES = (
  "orange-cam-capture orange-cam-yolo orange-cam-face "
  "orange-obj-capture orange-obj-yolo orange-obj-vectors"
)


def busy_ports(ports) -> list[int]:
  """Ports a TCP bind on 0.0.0.0 fails for (something else already owns them)."""
  busy = []
  for port in ports:
    s = socket.socket()
    try:
      s.bind(("0.0.0.0", port))
    except OSError:
      busy.append(port)
    finally:
      s.close()
  return busy


def new_exits(children, reported):
  """(name, exit code) of children that stopped since the last call; each is reported once."""
  exits = []
  for name, proc in children:
    rc = proc.poll()
    if rc is not None and name not in reported:
      reported.add(name)
      exits.append((name, rc))
  return exits


def main():
  parser = argparse.ArgumentParser(description="Run combined camera + face + object backend")
  parser.add_argument("--only", choices=("all", "face", "object"), default="all")
  args = parser.parse_args()

  busy = busy_ports(TCP_PORTS)
  if busy:
    print(f"[launcher] Ports already in use: {', '.join(map(str, busy))}. "
          f"Stop the old services first: sudo systemctl stop {OLD_SERVICES}", flush=True)
    sys.exit(1)

  scripts = build_process_list(args.only)
  children: list[tuple[str, subprocess.Popen]] = []

  def shutdown(*_):
    for name, proc in reversed(children):
      if proc.poll() is None:
        print(f"[launcher] Stopping {name}...", flush=True)
        proc.terminate()
    deadline = time.monotonic() + 5.0
    for name, proc in reversed(children):
      remaining = max(0.1, deadline - time.monotonic())
      try:
        proc.wait(timeout=remaining)
      except subprocess.TimeoutExpired:
        print(f"[launcher] Killing {name}...", flush=True)
        proc.kill()

  signal.signal(signal.SIGTERM, shutdown)

  try:
    for script in scripts:
      path = os.path.join(HERE, script)
      print(f"[launcher] Starting {script}...", flush=True)
      proc = subprocess.Popen([sys.executable, "-u", path], cwd=HERE)
      children.append((script, proc))
      if script == "camera_capture.py":
        time.sleep(1.0)  # let IPC sockets bind before subscribers connect
      else:
        time.sleep(0.3)

    print("[launcher] All processes running. Press Ctrl+C to stop.", flush=True)
    reported = set()
    while True:
      for name, rc in new_exits(children, reported):
        print(f"[launcher] {name} exited with code {rc}", flush=True)
      if all(proc.poll() is not None for _, proc in children):
        break
      time.sleep(1.0)
  except KeyboardInterrupt:
    print("\n[launcher] Shutting down...", flush=True)
  finally:
    shutdown()


if __name__ == "__main__":
  main()
