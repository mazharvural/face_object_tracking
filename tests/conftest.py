import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "gui"):
  if str(path) not in sys.path:
    sys.path.insert(0, str(path))


@pytest.fixture(scope="session")
def qapp():
  from PySide6.QtWidgets import QApplication
  return QApplication.instance() or QApplication([])
