import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no window needed
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from video_view import VideoView  # noqa: E402

app = QApplication.instance() or QApplication([])


class LiveSelectTest(unittest.TestCase):
  def setUp(self):
    self.view = VideoView()
    self.view.resize(640, 480)
    self.view.setPixmap(QPixmap(640, 480))
    self.view.start_selection(640, 480)
    self.released = []
    self.view.released.connect(lambda: self.released.append(True))

  def mouse(self, kind, point):
    p = QPointF(point)
    return QMouseEvent(kind, p, p, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)

  def drag(self, a, b):
    self.view.mousePressEvent(self.mouse(QEvent.MouseButtonPress, a))
    self.view.mouseMoveEvent(self.mouse(QEvent.MouseMove, b))
    self.view.mouseReleaseEvent(self.mouse(QEvent.MouseButtonRelease, b))

  def test_release_is_signalled(self):
    self.drag(QPoint(10, 10), QPoint(100, 80))
    self.assertEqual(self.released, [True])

  def test_selection_survives_new_frames(self):
    self.drag(QPoint(10, 10), QPoint(100, 80))
    self.view.setPixmap(QPixmap(640, 480))  # the video keeps playing
    self.assertEqual(self.view.selection(), QRect(QPoint(10, 10), QPoint(100, 80)).normalized())

  def test_click_is_not_a_drag(self):
    clicks = []
    self.view.clicked.connect(clicks.append)
    self.drag(QPoint(100, 100), QPoint(102, 101))
    self.assertEqual(clicks, [QPoint(100, 100)])  # 640x480 widget == 640x480 frame
    self.assertEqual(self.released, [])
    self.assertIsNone(self.view.selection())

  def test_click_in_black_bar_is_ignored(self):
    self.view.resize(800, 480)  # 640x480 video centred: bars are x < 80 and x >= 720
    clicks = []
    self.view.clicked.connect(clicks.append)
    self.drag(QPoint(20, 100), QPoint(21, 100))
    self.assertEqual(clicks, [])
    self.assertIsNone(self.view.selection())
    self.drag(QPoint(400, 100), QPoint(401, 100))
    self.assertEqual(len(clicks), 1)

  def test_press_in_black_bar_cancels_old_drag(self):
    self.view.resize(800, 480)
    self.drag(QPoint(200, 100), QPoint(300, 200))
    self.drag(QPoint(20, 100), QPoint(40, 150))
    self.assertIsNone(self.view.selection())
    self.assertEqual(self.released, [True])

  def test_drag_after_click_still_works(self):
    self.drag(QPoint(100, 100), QPoint(101, 100))
    self.drag(QPoint(10, 10), QPoint(100, 80))
    self.assertEqual(self.released, [True])
    self.assertIsNotNone(self.view.selection())


if __name__ == "__main__":
  unittest.main()
