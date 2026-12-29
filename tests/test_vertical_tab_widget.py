"""
The generic tabs down the left of a page, with no scene.
"""
import os
import weakref

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtTest, QtWidgets

from skinned_alive.ui.widgets import library


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def test_pages_are_made_when_they_are_shown():
    """
    Each page is made once, a tab with nothing to show says so, and new tabs take
    the place of the old ones.

    """
    made = []

    def tab(key, gives_widget=True):
        """
        Describes a tab which notes when its page is made.

        Args:
            key: The key.
            gives_widget: False for a tab with nothing to show.

        Returns:
            The VerticalTab.

        """
        def create():
            """
            Makes the page.

            Returns:
                A label, or None.

            """
            made.append(key)
            return QtWidgets.QLabel(key) if gives_widget else None

        return library.VerticalTab(
            key=key,
            label=key,
            create=create,
        )

    def shown_text():
        """
        Gives the text on the page which is shown.

        Returns:
            The text.

        """
        return widget._stack.currentWidget().findChild(QtWidgets.QLabel).text()

    widget = library.VerticalTabWidget()
    clicked = []
    widget.tab_clicked.connect(clicked.append)
    assert widget.current() is None

    widget.set_tabs([tab("a"), tab("b"), tab("c", gives_widget=False)])
    assert (widget.keys(), widget.current(), made) == (["a", "b", "c"], "a", ["a"])

    for key in ("b", "a", "b"):
        QtTest.QTest.mouseClick(widget._buttons[key], QtCore.Qt.LeftButton)
        assert shown_text() == key
        assert [name for name, button in widget._buttons.items() if button.isChecked()] == [key]
    assert made == ["a", "b"]
    assert clicked == ["b", "a", "b"]

    widget.set_current("c")
    assert shown_text() == "Nothing to show"
    assert clicked == ["b", "a", "b"]

    widget.set_tabs([tab("d"), tab("b")], current="b")
    assert (widget.keys(), widget.current(), widget._stack.count()) == (["d", "b"], "b", 1)
    widget.set_tabs([tab("d")], current="b")
    assert widget.current() == "d"
    widget.set_tabs([])
    assert (widget.keys(), widget.current(), widget._stack.count()) == ([], None, 0)


# ----------------------------------------------------------------------------------------------------------------------
def test_names_are_cut_short_when_there_is_no_room():
    """
    A tab is as tall as its name, and shrinks rather than making the widget taller.

    """
    widget = library.VerticalTabWidget()
    widget.set_tabs([
        library.VerticalTab(key=key, label=label, create=lambda: None)
        for key, label in (("a", "Deformer stack"), ("b", "Skin"))
    ])
    long, short = widget._buttons["a"], widget._buttons["b"]
    widget.resize(200, 400)
    widget.show()
    QtWidgets.QApplication.processEvents()
    assert long.size() == long.sizeHint() and short.size() == short.sizeHint()
    assert (long.shown_text(), short.shown_text()) == ("Deformer stack", "Skin")
    assert long.height() > short.height() and long.height() > long.width()

    widget.resize(200, 80)
    QtWidgets.QApplication.processEvents()
    assert widget.height() == 80
    assert long.height() < long.sizeHint().height()
    assert long.shown_text() != "Deformer stack"
    assert not widget.grab().isNull()
    widget.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons_do_not_keep_the_widget():
    """
    The widget goes as soon as nothing holds it, even with its old buttons waiting to
    be deleted. If they held it, deleting the last of them would crash.

    """
    widget = library.VerticalTabWidget()
    widget.set_tabs([
        library.VerticalTab(key=key, label=key, create=lambda: None)
        for key in ("a", "b")
    ])
    widget.set_tabs([])
    reference = weakref.ref(widget)
    del widget
    assert reference() is None
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
