"""
The label of the BorderedContainer, laid out offscreen: which side of the border
it is on, and where the widgets are aligned to when it is longer than them.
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
def make_container(**kwargs):
    """
    Makes a container with one 20 pixel square in it, laid out at its size hint.

    Args:
        kwargs: What to give the BorderedContainer.

    Returns:
        The container and the square.

    """
    from Qt import QtWidgets
    from skinned_alive.ui.widgets.library import BorderedContainer

    container = BorderedContainer(margin=4, **kwargs)
    square = QtWidgets.QWidget()
    square.setFixedSize(20, 20)
    container.add_widget(square, label="square")
    settle(container)
    return container, square


# ----------------------------------------------------------------------------------------------------------------------
def settle(container):
    """
    Lays the container out at its size hint.

    Args:
        container: The container.

    """
    from Qt import QtCore

    # -- A hidden widget is not laid out when it is resized
    container.setAttribute(QtCore.Qt.WA_DontShowOnScreen)
    container.show()
    container.layout().activate()
    container.resize(container.sizeHint())


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label", [None, ""])
def test_no_label_takes_no_space(qt_application, label):
    """
    Without a label the container is only as large as the widgets and margins.

    """
    container, square = make_container(label=label)

    assert container.label() == ""
    assert (container.width(), container.height()) == (28, 28)
    assert (square.x(), square.y()) == (4, 4)

    # -- The border still fills it when it is given more than it asks for
    container.resize(60, 50)
    assert container._border_rect() == container.rect()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["AlignLeft", "AlignRight", "AlignTop", "AlignBottom"])
def test_label_location(qt_application, side):
    """
    The label is on the side asked for, and the border keeps its size at the top or
    left when the label is longer.

    """
    from Qt import QtCore

    location = getattr(QtCore.Qt, side)
    container, square = make_container(label="A rather long label", label_location=location)
    label = container._label.geometry()
    border = container._border_rect()

    assert container.label_location() == location
    assert (border.width(), border.height()) == (28, 28)
    assert not label.intersects(border)

    if side in ("AlignLeft", "AlignRight"):
        assert label.height() > border.height()
        assert label.height() > label.width()
        assert border.top() == label.top() == 0
        assert (label.left() < border.left()) == (side == "AlignLeft")
    else:
        assert label.width() > border.width()
        assert label.width() > label.height()
        assert border.left() == label.left() == 0
        assert (label.top() < border.top()) == (side == "AlignTop")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["AlignLeft", "AlignRight"])
def test_turned_text_is_below_the_top(qt_application, side):
    """
    Text on the left or right ends a little below the top of the border, and there
    is room for all of it.

    """
    from Qt import QtCore

    container, square = make_container(label="Files", label_location=getattr(QtCore.Qt, side))
    label = container._label
    assert label.TOP_INSET > 0
    assert label.height() >= label.TOP_INSET + label.fontMetrics().horizontalAdvance("Files")

    image = label.grab().toImage()
    background = image.pixelColor(0, 0)
    inset = int(label.TOP_INSET * image.devicePixelRatio())
    assert all(
        image.pixelColor(x, y) == background
        for x in range(image.width())
        for y in range(inset - 1)
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_label_can_be_changed(qt_application):
    """
    The label can be moved, and taken away again.

    """
    from Qt import QtCore

    container, square = make_container(label="Files")
    container.set_label_location(QtCore.Qt.AlignLeft)
    settle(container)
    assert container._border_rect().left() > 0

    container.set_label(None)
    settle(container)
    assert (container.width(), container.height()) == (28, 28)


# ----------------------------------------------------------------------------------------------------------------------
def test_other_locations_are_refused(qt_application):
    """
    Only the four sides can be used.

    """
    from Qt import QtCore

    with pytest.raises(ValueError):
        make_container(label="Files", label_location=QtCore.Qt.AlignCenter)
