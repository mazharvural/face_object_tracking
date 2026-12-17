"""The video area: shows frames and, while selecting an object, lets the user click or drag a box."""
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel, QSizePolicy

from boxes import CYAN

MIN_SELECTION = 10  # px in frame coordinates
CLICK_SLOP = 5  # px in widget coordinates; a press-release moving less than this is a click


class VideoView(QLabel):
  """Shows the video; while selecting, lets the user drag a box on the live video.
  The box is kept in widget coordinates, so it stays put while new frames arrive."""
  confirmed = Signal()
  cancelled = Signal()
  released = Signal()  # the drag ended: the window keeps the frame the box was drawn on
  clicked = Signal(QPoint)  # press-release without a drag; the point is in frame coordinates

  def __init__(self):
    super().__init__("Camera image will appear here")
    self.setAlignment(Qt.AlignCenter)
    self.setStyleSheet("background-color: black; color: white;")
    self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)  # else it grows every frame
    self.setFocusPolicy(Qt.ClickFocus)  # needed to receive Enter / Esc
    self.frame_size = None  # (w, h) of the video frames; None = not selecting
    self.start = self.end = None  # drag corners in widget coordinates

  @property
  def selecting(self):
    return self.frame_size is not None

  def start_selection(self, w, h):
    self.frame_size = (w, h)
    self.start = self.end = None
    self.setCursor(Qt.CrossCursor)
    self.setFocus()

  def stop_selection(self):
    self.frame_size = None
    self.start = self.end = None
    self.unsetCursor()
    self.update()

  def image_rect(self):
    """Where the scaled pixmap sits inside the label (centered, black bars around it)."""
    rect = QRect(QPoint(0, 0), self.pixmap().size())
    rect.moveCenter(self.rect().center())
    return rect

  def to_frame(self, point):
    """Widget coordinates -> frame pixel coordinates, clamped to the frame."""
    r = self.image_rect()
    w, h = self.frame_size
    x = (point.x() - r.left()) * w / r.width()
    y = (point.y() - r.top()) * h / r.height()
    return QPoint(int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1)))

  def selection(self):
    """The dragged box in frame coordinates, or None if there is none or it is too small."""
    if self.start is None or self.end is None:
      return None
    rect = QRect(self.to_frame(self.start), self.to_frame(self.end)).normalized()
    if rect.width() < MIN_SELECTION or rect.height() < MIN_SELECTION:
      return None
    return rect

  def mousePressEvent(self, event):
    if not self.selecting:
      return super().mousePressEvent(event)
    point = event.position().toPoint()
    if not self.image_rect().contains(point):
      self.start = self.end = None  # a press in the bars cancels the old drag, so move/release ignore it
      self.update()
      return  # the black bars around the video are not part of it
    self.start = self.end = point
    self.update()

  def mouseMoveEvent(self, event):
    if not self.selecting or self.start is None:
      return super().mouseMoveEvent(event)
    self.end = event.position().toPoint()
    self.update()  # asks Qt to call paintEvent soon

  def mouseReleaseEvent(self, event):
    if not self.selecting or self.start is None:
      return super().mouseReleaseEvent(event)
    self.end = event.position().toPoint()
    if (self.end - self.start).manhattanLength() < CLICK_SLOP:
      point = self.to_frame(self.start)
      self.start = self.end = None  # no dashed box for a click
      self.update()
      self.clicked.emit(point)
      return
    self.update()
    self.released.emit()

  def paintEvent(self, event):
    super().paintEvent(event)  # the label draws the pixmap first
    if not self.selecting or self.start is None:
      return
    painter = QPainter(self)
    painter.setPen(QPen(CYAN, 2, Qt.DashLine))
    painter.setBrush(QColor(0, 220, 220, 50))
    painter.drawRect(QRect(self.start, self.end).normalized())
    painter.end()

  def keyPressEvent(self, event):
    if self.selecting and event.key() in (Qt.Key_Return, Qt.Key_Enter):
      self.confirmed.emit()
    elif self.selecting and event.key() == Qt.Key_Escape:
      self.cancelled.emit()
    else:
      super().keyPressEvent(event)
