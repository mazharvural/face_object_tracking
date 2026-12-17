"""Orange Pi Camera: face and object recognition in one window, with Face | Object tabs.

  python3 gui/combined_gui.py                 # find the Orange Pi via its UDP beacon
  python3 gui/combined_gui.py 192.168.1.50    # or connect to a known IP
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # combined_v3/, for ports.py

from PySide6.QtWidgets import QApplication, QTabWidget  # noqa: E402

from boxes import face_boxes  # noqa: E402
from common import CameraWindow  # noqa: E402
from face_panel import FacePanel  # noqa: E402
from object_panel import ObjectPanel  # noqa: E402
from video_view import VideoView  # noqa: E402

MODES = ("face", "object")  # tab index -> mode


def tab_title(name, enrolling):
  """A tab's title; it shows an enrollment that keeps running while the other tab is open."""
  return f"{name} (enrolling…)" if enrolling else name


def status_line(display_fps, stats, mode, face_online, object_online, panel_text):
  """The status line under the video. YOLO FPS is the active mode's; both backends get a ✓ or ✗."""
  mark = lambda online: "✓" if online else "✗"  # noqa: E731
  return (
    f"Display FPS: {display_fps:.1f}   |   Camera FPS: {stats['cam']:.1f}"
    f"   |   YOLO FPS: {stats[f'{mode}_yolo']:.1f}   |   CPU: {stats['cpu']:.0f}%   |   RAM: {stats['ram']:.0f}%"
    f"   |   Face {mark(face_online)} · Object {mark(object_online)}   |   {panel_text}"
  )


class MainWindow(CameraWindow):
  def __init__(self, host=None):
    self.last_frame = None  # newest video frame; the Object panel crops its selection from it
    super().__init__("Orange Pi Camera", host)
    self.tabs.currentChanged.connect(self.on_tab_changed)

  # --- CameraWindow hooks ---

  def create_video_view(self):
    return VideoView()

  def build_side_panel(self):
    self.face_panel = FacePanel(self.send_face)
    self.object_panel = ObjectPanel(self.send_object, self.video_view, lambda: self.last_frame)
    self.tabs = QTabWidget()
    self.tabs.setFixedWidth(260)
    self.tabs.addTab(self.face_panel, "Face")
    self.tabs.addTab(self.object_panel, "Object")
    self.face_panel.enroll_changed.connect(lambda on: self.tabs.setTabText(0, tab_title("Face", on)))
    self.object_panel.enroll_changed.connect(lambda on: self.tabs.setTabText(1, tab_title("Object", on)))
    return self.tabs

  def box_makers(self):
    return {"face": face_boxes, "object": self.object_panel.make_boxes}

  def active_mode(self):
    return MODES[self.tabs.currentIndex()]

  def on_face_state(self, state):
    self.face_panel.handle_state(state)

  def on_object_state(self, state):
    self.object_panel.handle_state(state)

  def status_text(self, display_fps, stats):
    panel = self.face_panel if self.active_mode() == "face" else self.object_panel
    return status_line(display_fps, stats, self.active_mode(), bool(self.face_panel.state),
                       bool(self.object_panel.state), panel.status_text())

  # --- tabs and video ---

  def on_tab_changed(self, index):
    if MODES[index] != "object" and self.video_view.selecting:
      self.object_panel.cancel_selection()  # no orange boxes or pending pick on the Face tab

  def show_frame(self, image, all_boxes, stats):
    self.last_frame = image  # the video keeps playing while an object is being selected
    super().show_frame(image, all_boxes, stats)


def main():
  app = QApplication(sys.argv)
  app.setDesktopFileName("orange-pi-camera")  # ties the window to the .desktop launcher icon
  window = MainWindow(sys.argv[1] if len(sys.argv) > 1 else None)
  window.show()
  sys.exit(app.exec())


if __name__ == "__main__":
  main()
