"""
Icons are the size they are asked to be, whatever the display scale is.

Qt only reads the scale when it starts, so each one is checked in a process of its own.
"""
import os
import subprocess
import sys

import pytest

import skinned_alive

MEASURE = """
import numpy as np
from Qt import QtCore, QtGui, QtWidgets
application = QtWidgets.QApplication([])
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import pixmaps

pink = QtGui.QColor("#ff00ff")
path = resources.icon("bone")
ratio = application.devicePixelRatio()
pixmap = pixmaps.tinted_pixmap(
    path=path,
    size=QtCore.QSize(16, 16),
    colour=pink,
    device_pixel_ratio=ratio,
)
sizes = [pixmap.width() / ratio]

opacity = library.OpacityButton(label="Bones", icon_path=path, colour=pink)
opacity.set_value(0.0)
for button in (library.ColourButton(label="Bones", icon_path=path, colour=pink), opacity):
    button.setFixedSize(38, 26)
    image = button.grab().toImage().convertToFormat(QtGui.QImage.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4).astype(int)
    is_icon = (pixels[..., 0] - pixels[..., 1] > 90) & (pixels[..., 2] - pixels[..., 1] > 90)
    sizes.append((np.ptp(np.nonzero(is_icon)[0]) + 1) / ratio)
print("SIZES", ratio, *sizes)
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scale", ["1", "1.5", "2"])
def test_icons_are_the_size_asked_for(scale, tmp_path):
    """
    The scale of the display is only counted once, and buttons which draw their own
    icons have them the same size as those which leave it to Qt.

    """
    project = os.path.dirname(os.path.dirname(skinned_alive.__file__))
    result = subprocess.run(
        [sys.executable, "-c", MEASURE],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=project,
        env={
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "QT_SCALE_FACTOR": scale,
            "PYSCRIBBLE_STORAGE_DIR": str(tmp_path),
        },
    )
    lines = [
        line
        for line in result.stdout.splitlines()
        if line.startswith("SIZES")
    ]
    assert lines, result.stderr
    ratio, pixmap, left_to_qt, drawn_by_button = map(float, lines[0].split()[1:])
    assert ratio == float(scale)
    assert pixmap == 16

    # -- The bone is a little smaller than the 16 pixels it is drawn in
    assert 12.5 <= left_to_qt <= 15
    assert abs(left_to_qt - drawn_by_button) <= 1
