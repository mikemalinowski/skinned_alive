"""
The Preferences panel: which preferences it shows, where it puts them, and
that only Save stores what the user changed.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.extensions.panels.plugins import preferences as preferences_panel


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def declared(qt_application):
    """
    Declares the preferences the tests look for, under a tab of their own.
    Declarations are kept between tests, so this only happens once.

    """
    preferences.declare_preference(
        preference_id="paneltest.size",
        default_value=1.0,
        ui_type="float",
        label="Size",
    )
    preferences.declare_preference(
        preference_id="paneltest.points.colour",
        default_value=[1.0, 0.0, 0.0, 1.0],
        ui_type="rgba",
    )
    preferences.declare_preference(
        preference_id="paneltest.points.outline.thickness",
        default_value=2,
        ui_type="int",
        label="Outline Thickness",
    )

    # -- None of these are shown
    preferences.declare_preference(
        preference_id="internal.paneltest.secret",
        default_value=True,
        ui_type="bool",
    )
    preferences.declare_preference(
        preference_id="paneltestnoperiod",
        default_value=True,
        ui_type="bool",
    )
    preferences.declare_preference(
        preference_id="paneltest.hidden",
        default_value=True,
        ui_type=None,
    )


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def panel(app):
    """
    Gives a preferences panel which is not in a host.

    """
    created = preferences_panel.PreferencesPanel(application=app)
    yield created
    created.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def tab_titles(panel):
    """
    Gives the title of every tab.

    Args:
        panel: The preferences panel.

    Returns:
        The titles, in order.

    """
    return [
        panel.tabs.tabText(index)
        for index in range(panel.tabs.count())
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_only_valid_preferences_are_shown(panel):
    """
    Internal ids, ids with no period and preferences with no ui_type are left
    out.

    """
    assert "paneltest.size" in panel.widgets
    assert "paneltest.points.colour" in panel.widgets
    assert "internal.paneltest.secret" not in panel.widgets
    assert "paneltestnoperiod" not in panel.widgets
    assert "paneltest.hidden" not in panel.widgets
    assert "Internal" not in tab_titles(panel)


# ----------------------------------------------------------------------------------------------------------------------
def test_where_a_preference_goes():
    """
    The first part is the tab, each part between is a group box, and the last
    is the label unless one was declared.

    """
    declarations = preferences.preference_declarations()

    placement = preferences_panel.placement_of(declaration=declarations["paneltest.size"])
    assert placement == ("Paneltest", [], "Size")

    placement = preferences_panel.placement_of(declaration=declarations["paneltest.points.colour"])
    assert placement == ("Paneltest", ["Points"], "Colour")

    placement = preferences_panel.placement_of(declaration=declarations["paneltest.points.outline.thickness"])
    assert placement == ("Paneltest", ["Points", "Outline"], "Outline Thickness")


# ----------------------------------------------------------------------------------------------------------------------
def test_group_boxes_nest_inside_their_tab(panel):
    """
    The group boxes are built inside one another, on the tab of the first part.

    """
    assert "Paneltest" in tab_titles(panel)

    thickness = panel.widgets["paneltest.points.outline.thickness"]
    outline = thickness.parentWidget()
    points = outline.parentWidget()
    assert isinstance(outline, QtWidgets.QGroupBox) and outline.title() == "Outline"
    assert isinstance(points, QtWidgets.QGroupBox) and points.title() == "Points"

    # -- Both rows of the Points group are in the same group box
    assert panel.widgets["paneltest.points.colour"].parentWidget() is points


# ----------------------------------------------------------------------------------------------------------------------
def test_cancel_stores_nothing(panel):
    """
    A change is thrown away by Cancel.

    """
    panel.widgets["paneltest.size"].set_value(5.0)
    panel.cancel()
    assert preferences.get_preference(preference_id="paneltest.size") == 1.0
    assert preferences.snapshot() == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_save_stores_only_what_changed(panel):
    """
    Save stores the changed value, and leaves the others at their defaults
    rather than writing them to the file.

    """
    panel.widgets["paneltest.size"].set_value(5.0)
    panel.save()
    assert preferences.snapshot() == {"paneltest.size": 5.0}


# ----------------------------------------------------------------------------------------------------------------------
def test_a_value_the_widget_cannot_show_shows_the_default(app):
    """
    An old stored value, such as a hex colour for an rgba preference, is shown
    as the default rather than stopping the panel from opening.

    """
    preferences.set_preference(preference_id="paneltest.points.colour", value="#00ff00")

    created = preferences_panel.PreferencesPanel(application=app)
    assert created.widgets["paneltest.points.colour"].get_value() == [1.0, 0.0, 0.0, 1.0]
    created.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_side_names_are_a_table(panel):
    """
    The left and right names are edited in a table, and only what the user changes
    is stored, as the text it has always been.

    """
    widget = panel.widgets["transforms.names.sides"]
    default = preferences.get_preference(preference_id="transforms.names.sides")
    table = widget.table
    assert [table.horizontalHeaderItem(column).text() for column in range(2)] == ["Left", "Right"]
    assert table.rowCount() == 5
    assert widget.get_value() == default

    # -- A new row only counts once both of its cells are filled in
    changes = []
    widget.value_changed.connect(lambda: changes.append(widget.get_value()))
    panel.show()
    widget.add_button.click()
    assert widget.get_value() == default and not changes
    for column, typed in enumerate(("Le ft,", "Right")):
        table.setCurrentCell(5, column)
        table.editItem(table.item(5, column))
        editor = table.viewport().findChild(QtWidgets.QLineEdit)
        editor.setText(typed)
        delegate = table.itemDelegate()
        delegate.commitData.emit(editor)
        delegate.closeEditor.emit(editor)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert changes == [default, f"{default}, Left Right"]

    table.selectRow(0)
    widget.remove_button.click()
    assert not widget.get_value().startswith("_l _r")
    panel.save()
    assert preferences.snapshot() == {"transforms.names.sides": "_L _R, _LF _RT, L_ R_, l_ r_, Left Right"}
    transforms = skinned_alive.library("transforms")
    assert transforms.counterpart_name("Left_arm") == "Right_arm"
    assert transforms.counterpart_name("hand_l") is None
