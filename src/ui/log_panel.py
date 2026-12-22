"""In-app log console. File logging is configured in main.py; this panel
shows INFO+ user-facing events."""
from __future__ import annotations

import logging

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QPlainTextEdit


class QtLogHandler(logging.Handler, QObject):
    record_ready = pyqtSignal(str)

    def __init__(self):
        logging.Handler.__init__(self)
        QObject.__init__(self)

    def emit(self, record):
        msg = self.format(record)
        try:
            self.record_ready.emit(msg)
        except RuntimeError:
            pass


class LogPanel(QPlainTextEdit):
    """Docked console. Also collects lines for saving into the session."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        self.lines: list[str] = []
        self._handler = QtLogHandler()
        self._handler.setLevel(logging.INFO)
        self._handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        self._handler.record_ready.connect(self._append)
        logging.getLogger("dtree").addHandler(self._handler)


    def detach(self):
        """Отцепить хендлер от логгера до закрытия приложения, чтобы
        logging.shutdown не трогал уже удалённый Qt-объект."""
        logging.getLogger("dtree").removeHandler(self._handler)
        self._handler.close()
        # Последняя сильная ссылка умирает: Qt-объект удаляется штатно,
        # слабая ссылка выпадает из logging._handlerList, и shutdown
        # больше не пытается дергать удалённый QObject.
        self._handler = None


    MAX_LINES = 5000
    def _append(self, text: str):
        self.lines.append(text)
        if len(self.lines) > self.MAX_LINES:
            del self.lines[:-self.MAX_LINES]
        self.appendPlainText(text)
