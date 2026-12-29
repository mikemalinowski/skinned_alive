"""
The generic weight table widget, driven offscreen with no application: its
data, its signals, hide zero, locks, and that it imports nothing from
skinned_alive but the widget library.
"""
import ast
import os

import numpy as np
import pytest

from skinned_alive.extensions.panels.plugins.weight_editor import weight_table
from skinned_alive.extensions.panels.plugins.weight_editor.weight_table import Operation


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
def make_data():
    """
    Three rows in two groups and four columns; column 2 is all zero.

    Returns:
        The WeightTableData.

    """
    return weight_table.WeightTableData(
        values=[
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.2, 0.3, 0.0, 0.5],
        ],
        row_labels=["0", "1", "7"],
        column_labels=["Hip", "Knee", "Unused", "Ankle"],
        row_groups=[("legs", 0, 2), ("feet", 2, 3)],
        column_parents=[-1, 0, -1, 1],
        row_sum=1.0,
    )


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def widget(qt_application):
    """
    Gives a widget showing make_data, with hide zero on and A to Z order.

    """
    table = weight_table.WeightTableWidget(data=make_data())
    table.set_view_state({"hide_zero": True, "flat": True, "operation": "add"})
    yield table
    table.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_zero_columns_are_hidden(widget):
    """
    Checks columns with no weight are hidden while hide zero is on, and shown
    when it is off.

    Args:
        widget: A weight table widget showing make_data.

    """
    shown = [
        widget.data().column_labels[column]
        for column in widget.model().columns
    ]
    assert shown == ["Ankle", "Hip", "Knee"]

    widget.set_view_state({"hide_zero": False})
    assert len(widget.model().columns) == 4


# ----------------------------------------------------------------------------------------------------------------------
def test_apply_emits_one_commit_with_before_and_after(widget):
    """
    Checks apply emits one commit with the rows and their values before and
    after, keeping the row sum, and one preview.

    Args:
        widget: A weight table widget showing make_data.

    """
    committed = []
    previewed = []
    widget.values_committed.connect(lambda rows, before, after: committed.append((rows, before, after)))
    widget.values_previewed.connect(previewed.append)

    widget.select_cells(rows=[0, 1], data_columns=[1, 1])
    assert widget.apply(amount=0.25)

    assert len(committed) == 1
    rows, before, after = committed[0]
    assert list(rows) == [0, 1]
    assert before[:, 1] == pytest.approx([0.5, 0.0])
    assert after[:, 1] == pytest.approx([0.75, 0.25])
    assert after.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert widget.values()[0, 1] == pytest.approx(0.75)
    assert len(previewed) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_an_edit_which_changes_nothing_emits_nothing(widget):
    """
    Checks an edit which leaves the values as they were emits no commit.

    Args:
        widget: A weight table widget showing make_data.

    """
    committed = []
    widget.values_committed.connect(lambda *args: committed.append(args))

    widget.select_cells(rows=[1], data_columns=[0])
    widget.apply(amount=0.5)

    assert not committed


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drag_previews_then_cancels(widget):
    """
    Checks a drag previews its values, and cancelling puts them back and
    reports the rows.

    Args:
        widget: A weight table widget showing make_data.

    """
    cancelled = []
    widget.edit_cancelled.connect(cancelled.append)
    widget.select_cells(rows=[2], data_columns=[0])

    assert widget.begin_edit(operation=Operation.SET)
    widget.preview_edit(amount=0.6)
    assert widget.values()[2, 0] == pytest.approx(0.6)

    widget.cancel_edit()
    assert widget.values()[2] == pytest.approx([0.2, 0.3, 0.0, 0.5])
    assert list(cancelled[0]) == [2]


# ----------------------------------------------------------------------------------------------------------------------
def test_typing_sets_every_selected_cell(widget):
    """
    Checks typing a value into one cell sets every selected cell.

    Args:
        widget: A weight table widget showing make_data.

    """
    widget.select_cells(rows=[0, 2], data_columns=[0, 0])
    shown = list(widget.model().columns).index(0)

    widget.model().setData(widget.model().index(0, shown), "0.1")
    assert widget.values()[[0, 2], 0] == pytest.approx([0.1, 0.1])


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_hold_cells_and_are_reported(widget):
    """
    Checks a column lock holds its cells during an edit, marks the row as
    limited, and is reported through locks_changed.

    Args:
        widget: A weight table widget showing make_data.

    """
    reported = []
    widget.locks_changed.connect(lambda kind, indices, locked: reported.append((kind, indices, locked)))

    widget.set_locks(kind="column", indices=[3], locked=True)
    widget.select_cells(rows=[2], data_columns=[0])
    widget.apply(amount=1.0, operation=Operation.SET)

    # -- The locked 0.5 stays, so the edit is limited
    assert widget.values()[2] == pytest.approx([0.5, 0.0, 0.0, 0.5])
    assert widget.model().limited[2]
    assert reported[0][0] == "column"
    assert list(reported[0][1]) == [3]
    assert reported[0][2] is True


# ----------------------------------------------------------------------------------------------------------------------
def test_update_values_keeps_the_selection(widget):
    """
    Checks update_values changes the values and keeps the cell selection.

    Args:
        widget: A weight table widget showing make_data.

    """
    widget.select_cells(rows=[0], data_columns=[1])
    values = widget.values().copy()
    values[0] = [0.0, 1.0, 0.0, 0.0]

    widget.update_values(values=values)

    rows, columns = widget.selected_cells()
    assert (list(rows), list(columns)) == ([0], [1])
    assert widget.values()[0, 1] == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_a_value_given_to_a_hidden_column_shows_it(widget):
    """
    Checks a hidden zero column is shown once it is given weight.

    Args:
        widget: A weight table widget showing make_data.

    """
    values = widget.values().copy()
    values[1] = [0.5, 0.0, 0.5, 0.0]
    widget.update_values(values=values)

    assert 2 in widget.model().columns


# ----------------------------------------------------------------------------------------------------------------------
def test_view_changes_are_reported(widget):
    """
    Checks toggling the heatmap is reported through view_changed and kept in
    the view state.

    Args:
        widget: A weight table widget showing make_data.

    """
    states = []
    widget.view_changed.connect(states.append)

    widget._heat_button.click()
    assert states[-1]["heatmap"] is True
    assert widget.view_state()["heatmap"] is True


# ----------------------------------------------------------------------------------------------------------------------
def test_imports_only_the_widget_library_from_skinned_alive():
    """
    Checks the weight_table module imports nothing from skinned_alive but the
    widget library, so it stays a generic widget.

    """
    path = weight_table.__file__
    with open(path) as handle:
        tree = ast.parse(handle.read())

    allowed = ("skinned_alive.ui.widgets.library", "skinned_alive.ui.widgets.supporting")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [
                alias.name
                for alias in node.names
            ]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue

        for module in modules:
            if module.split(".")[0] == "skinned_alive":
                assert module.startswith(allowed), f"weight_table imports {module}"
