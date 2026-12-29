"""
A widget which plays a short video over and over, with no sound.

WebP and GIF are played by QtGui, which is always there. MP4 needs QtMultimedia, which
another application may have left out, so it is only imported for the first MP4, and
going without it is not an error.
"""
import logging
import os
from collections.abc import Sequence
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from . import theme

log = logging.getLogger(__name__)

# -- What is played with QtMultimedia. Anything else is a QMovie.
VIDEO_EXTENSIONS = (".mp4",)


# ----------------------------------------------------------------------------------------------------------------------
class ClipPlayer(QtWidgets.QWidget):
    """
    Plays the first of some files which it can. The whole picture always shows, with a
    plain background where it is a different shape to the widget.
    """

    # -- Emitted when none of the files could be played
    failed = QtCore.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        """
        Creates the player with nothing to play.

        Args:
            parent: The parent widget.

        """
        super().__init__(parent)
        self._image = QtGui.QImage()

        # -- The files left to try if this one does not play
        self._remaining: list[str] = []
        self._path = ""

        # -- What is playing, which is a QMovie or a QMediaPlayer, and where the
        # -- QMediaPlayer puts its pictures
        self._source: Any = None
        self._sink: Any = None

    # ------------------------------------------------------------------------------------------------------------------
    def play(self, paths: Sequence[str]) -> None:
        """
        Plays the first file which it can, from the start.

        Args:
            paths: The file paths, with the one to try first at the front.

        """
        self.stop()
        self._remaining = list(paths)
        self._play_next()

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """
        Stops, and lets go of the file.

        """
        source, self._source, self._sink = self._source, None, None
        self._remaining = []
        self._path = ""
        self._image = QtGui.QImage()
        if source is not None:
            source.stop()
            source.deleteLater()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def path(self) -> str:
        """
        Gives what is being played.

        Returns:
            The file path, or empty when nothing is.

        """
        return self._path

    # ------------------------------------------------------------------------------------------------------------------
    def image(self) -> QtGui.QImage:
        """
        Gives the picture which is showing.

        Returns:
            The image, which is null until the first one is ready.

        """
        return self._image

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws the picture in the middle, as large as it fits.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), theme.PANEL)
        if not self._image.isNull():
            size = QtCore.QSizeF(self._image.size()).scaled(QtCore.QSizeF(self.size()), QtCore.Qt.KeepAspectRatio)
            area = QtCore.QRectF(QtCore.QPointF(), size)
            area.moveCenter(QtCore.QRectF(self.rect()).center())
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
            painter.drawImage(area, self._image, QtCore.QRectF(self._image.rect()))
        painter.end()

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _play_next(self) -> None:
        """
        Starts the next file, or says that there are none left which play.

        """
        while self._remaining:
            self._path = self._remaining.pop(0)
            is_video = os.path.splitext(self._path)[1].lower() in VIDEO_EXTENSIONS
            if self._start_video() if is_video else self._start_movie():
                return

        self._path = ""
        self.failed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _start_movie(self) -> bool:
        """
        Plays the file with QtGui.

        Returns:
            True if it is playing.

        """
        movie = QtGui.QMovie(self._path, parent=self)
        if not movie.isValid() or not movie.jumpToFrame(0):
            log.warning("The clip %s could not be played: %s", self._path, movie.lastErrorString())
            movie.deleteLater()
            return False

        def on_frame_changed(number: int) -> None:
            """
            Shows a picture.

            Args:
                number: Which picture it is.

            """
            self._show(image=movie.currentImage())

        self._source = movie
        movie.frameChanged.connect(on_frame_changed)

        # -- A file can say to only play once
        movie.finished.connect(movie.start)
        self._show(image=movie.currentImage())
        movie.start()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _start_video(self) -> bool:
        """
        Plays the file with QtMultimedia.

        Returns:
            True if it is starting. Whether it can be played is only known later.

        """
        # -- Not from Qt, as Qt.py does not have QVideoSink
        try:
            from PySide6 import QtMultimedia
        except ImportError:
            log.info("The clip %s was not played, as there is no QtMultimedia", self._path)
            return False

        player = QtMultimedia.QMediaPlayer(self)
        sink = QtMultimedia.QVideoSink(player)

        def on_error(error: Any, text: str) -> None:
            """
            Goes on to the next file.

            Args:
                error: What kind of error it is.
                text: What went wrong.

            """
            if self._source is not player:
                return
            log.warning("The clip %s could not be played: %s", self._path, text)
            self._source, self._sink = None, None
            player.deleteLater()

            # -- Once the player is done telling us
            QtCore.QTimer.singleShot(0, self._play_next)

        def on_frame(frame: Any) -> None:
            """
            Shows a picture.

            Args:
                frame: The QVideoFrame.

            """
            if self._source is player and frame.isValid():
                self._show(image=frame.toImage())

        self._source, self._sink = player, sink
        player.errorOccurred.connect(on_error)
        sink.videoFrameChanged.connect(on_frame)
        player.setVideoSink(sink)
        player.setLoops(QtMultimedia.QMediaPlayer.Loops.Infinite)
        player.setSource(QtCore.QUrl.fromLocalFile(self._path))
        player.play()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _show(self, image: QtGui.QImage) -> None:
        """
        Shows a picture.

        Args:
            image: The picture.

        """
        self._image = image
        self.update()
