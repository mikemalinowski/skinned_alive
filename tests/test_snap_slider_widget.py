"""
The SnapSliderWidget, driven offscreen with mouse events: it follows a
drag, reports the value at release, and then springs back to rest.
"""
import os

import pytest


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt_application():
    """
    Gives the QApplication, creating one with the offscreen platform if
    there is none.

    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from Qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def slider(qt_application):
    """
    Gives a slider 200 pixels wide and 20 high, so its track is 160 wide.

    """
    from skinned_alive.ui.widgets.library.snap_slider_widget import SnapSliderWidget

    button = SnapSliderWidget()
    button.setFixedSize(200, 20)
    yield button
    button.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def send_mouse(widget, kind, x):
    """
    Sends a left button mouse event at x, halfway down the widget.

    Args:
        widget: The widget to send it to.
        kind: "press", "move" or "release".
        x: The x position, in pixels.

    """
    from Qt import QtCore, QtGui, QtWidgets

    types = {
        "press": QtCore.QEvent.Type.MouseButtonPress,
        "move": QtCore.QEvent.Type.MouseMove,
        "release": QtCore.QEvent.Type.MouseButtonRelease,
    }
    point = QtCore.QPointF(x, widget.height() * 0.5)
    buttons = QtCore.Qt.MouseButton.NoButton if kind == "release" else QtCore.Qt.MouseButton.LeftButton
    event = QtGui.QMouseEvent(
        types[kind],
        point,
        widget.mapToGlobal(point),
        QtCore.Qt.MouseButton.LeftButton,
        buttons,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(widget, event)


# ----------------------------------------------------------------------------------------------------------------------
def test_starts_at_rest(slider):
    """
    Checks a new slider sits at its rest value of zero.

    Args:
        slider: A 200 by 20 pixel SnapSliderWidget.

    """
    assert slider.value() == 0.0
    assert slider.rest_value() == 0.0


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_half_the_track_moves_half_the_range(slider):
    """
    Checks dragging over a quarter of the track moves the value by a quarter
    of the range, and that the drag start and finish are reported.

    Args:
        slider: A 200 by 20 pixel SnapSliderWidget.

    """
    started = []
    finished = []
    slider.drag_started.connect(started.append)
    slider.drag_finished.connect(finished.append)

    # -- The range is 2 over a 160 pixel track, so 40 pixels move it by 0.5
    send_mouse(slider, "press", 100)
    send_mouse(slider, "move", 140)
    assert slider.dragging()
    assert slider.value() == pytest.approx(0.5)

    send_mouse(slider, "release", 140)
    assert started == [0.0]
    assert finished == [pytest.approx(0.5)]


# ----------------------------------------------------------------------------------------------------------------------
def test_springs_back_after_reporting_the_release(slider):
    """
    Checks the slider springs back to rest after a drag, reporting the spring
    back last, once dragging is over.

    Args:
        slider: A 200 by 20 pixel SnapSliderWidget.

    """
    changes = []
    slider.value_changed.connect(lambda value: changes.append((value, slider.dragging())))

    send_mouse(slider, "press", 100)
    send_mouse(slider, "move", 60)
    send_mouse(slider, "release", 60)

    assert slider.value() == 0.0

    # -- The spring back comes last, once dragging is over
    assert changes[-1] == (0.0, False)
    assert changes[-2][0] == pytest.approx(-0.5)
    assert changes[-2][1] is True


# ----------------------------------------------------------------------------------------------------------------------
def test_a_click_does_not_move_it(slider):
    """
    Checks a press and release without moving is a click and leaves the value
    alone.

    Args:
        slider: A 200 by 20 pixel SnapSliderWidget.

    """
    clicked = []
    slider.clicked.connect(lambda: clicked.append(True))

    send_mouse(slider, "press", 100)
    send_mouse(slider, "release", 100)

    assert clicked == [True]
    assert slider.value() == 0.0


# ----------------------------------------------------------------------------------------------------------------------
def test_drag_speed_follows_the_width(slider):
    """
    Checks the drag step follows the track's width, so the whole range always
    spans the track.

    Args:
        slider: A 200 by 20 pixel SnapSliderWidget.

    """
    slider.setFixedSize(420, 20)
    send_mouse(slider, "press", 200)

    # -- Now the track is 380 wide, so the whole range is 380 pixels
    assert slider.drag_step() == pytest.approx(2.0 / 380.0)
    send_mouse(slider, "release", 200)


# ----------------------------------------------------------------------------------------------------------------------
def test_rest_value_is_clamped_and_moved_to(slider):
    """
    Checks a rest value beyond the range is clamped, and the slider moves to
    it.

    Args:
        slider: A 200 by 20 pixel SnapSliderWidget.

    """
    slider.set_rest_value(5.0)

    assert slider.rest_value() == 1.0
    assert slider.value() == 1.0
