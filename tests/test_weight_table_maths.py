"""
The weight table's edit maths, column order and zero columns. These are plain
numpy functions, so no Qt is needed.
"""
import numpy as np
import pytest

from skinned_alive.extensions.panels.plugins.weight_editor import weight_table
from skinned_alive.extensions.panels.plugins.weight_editor.weight_table import Operation, apply_edit


# ----------------------------------------------------------------------------------------------------------------------
def unlocked(values):
    """
    Gives a lock mask with nothing locked.

    Args:
        values: The values to match the shape of.

    Returns:
        A bool array of that shape, all False.

    """
    return np.zeros(np.shape(values), dtype=bool)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("operation, amount, expected", [
    (Operation.ADD, 0.25, 0.75),
    (Operation.ADD, -0.75, -0.25),
    (Operation.PERCENT, 0.5, 0.75),
    (Operation.SET, 0.2, 0.2),
])
def test_operations_without_row_sum(operation, amount, expected):
    """
    Checks each operation changes only the edited cell when there is no row
    sum, without clipping, and leaves the input unchanged.

    Args:
        operation: The edit operation.
        amount: The amount to edit by.
        expected: The edited cell's expected value.

    """
    values = np.array([[0.5, 0.5]])
    result = apply_edit(values, [0], [0], operation, amount, unlocked(values))

    # -- Without a row sum only the edited cell changes, and nothing is clipped
    assert result.block[0, 0] == pytest.approx(expected)
    assert result.block[0, 1] == pytest.approx(0.5)
    assert values[0, 0] == 0.5, "the input must not change"


# ----------------------------------------------------------------------------------------------------------------------
def test_row_sum_rescales_the_other_cells():
    """
    Checks that with a row sum the row's other cells share what is left in
    proportion to what they had.

    """
    values = np.array([[0.5, 0.3, 0.2, 0.0]])
    result = apply_edit(values, [0], [0], Operation.SET, 0.8, unlocked(values), row_sum=1.0)

    assert result.block.sum() == pytest.approx(1.0)
    assert result.block[0, 0] == pytest.approx(0.8)

    # -- The rest share the 0.2 left in proportion to what they had
    assert result.block[0, 1] == pytest.approx(0.12)
    assert result.block[0, 2] == pytest.approx(0.08)
    assert result.block[0, 3] == 0.0
    assert not len(result.limited)


# ----------------------------------------------------------------------------------------------------------------------
def test_locked_cells_keep_their_value_and_limit_the_edit():
    """
    Checks a locked cell keeps its value, limiting how far the edited cell can
    go, and that the row is reported as limited.

    """
    values = np.array([[0.4, 0.4, 0.2]])
    locked = unlocked(values)
    locked[0, 1] = True

    result = apply_edit(values, [0], [0], Operation.SET, 1.0, locked, row_sum=1.0)

    # -- The locked 0.4 stays, so the edited cell can only reach 0.6
    assert result.block[0, 1] == pytest.approx(0.4)
    assert result.block[0, 0] == pytest.approx(0.6)
    assert result.block.sum() == pytest.approx(1.0)
    assert list(result.limited) == [0]


# ----------------------------------------------------------------------------------------------------------------------
def test_asking_a_locked_cell_to_change_limits_its_row():
    """
    Checks an edit asked of a locked cell leaves it alone and reports its row
    as limited, while unlocked rows change.

    """
    values = np.array([[0.5, 0.5], [0.5, 0.5]])
    locked = unlocked(values)
    locked[1, 0] = True

    result = apply_edit(values, [0, 1], [0, 0], Operation.ADD, 0.1, locked)

    assert result.block[0, 0] == pytest.approx(0.6)
    assert result.block[1, 0] == pytest.approx(0.5)
    assert list(result.limited) == [1]


# ----------------------------------------------------------------------------------------------------------------------
def test_weight_with_nowhere_to_go_stays_on_the_edited_cell():
    """
    Checks that when every other cell is zero, the weight removed stays on the
    edited cell and the row is reported as limited.

    """
    values = np.array([[1.0, 0.0, 0.0]])
    result = apply_edit(values, [0], [0], Operation.ADD, -0.5, unlocked(values), row_sum=1.0)

    # -- Every other cell is zero, so nothing can take the 0.5 removed
    assert result.block[0] == pytest.approx([1.0, 0.0, 0.0])
    assert list(result.limited) == [0]


# ----------------------------------------------------------------------------------------------------------------------
def test_setting_every_cell_of_a_row_to_zero_puts_the_row_back():
    """
    Checks zeroing every cell of a row with a row sum leaves the row as it was
    and reports it as limited.

    """
    values = np.array([[0.5, 0.5]])
    result = apply_edit(values, [0, 0], [0, 1], Operation.SET, 0.0, unlocked(values), row_sum=1.0)

    assert result.block[0] == pytest.approx([0.5, 0.5])
    assert list(result.limited) == [0]


# ----------------------------------------------------------------------------------------------------------------------
def test_start_measures_from_before_a_drag():
    """
    Checks an edit given start values is measured from them, as during a drag,
    rather than from the current values.

    """
    values = np.array([[0.7, 0.3]])

    # -- The drag began at 0.5: adding 0.1 gives 0.6, not 0.8
    result = apply_edit(values, [0], [0], Operation.ADD, 0.1, unlocked(values), start=[0.5])
    assert result.block[0, 0] == pytest.approx(0.6)


# ----------------------------------------------------------------------------------------------------------------------
def test_rows_are_unique_and_sorted():
    """
    Checks the edit's rows are unique and sorted, with one block row each.

    """
    values = np.full((4, 2), 0.5)
    result = apply_edit(values, [3, 1, 3], [0, 0, 1], Operation.SET, 0.25, unlocked(values))

    assert list(result.rows) == [1, 3]
    assert result.block.shape == (2, 2)


# ----------------------------------------------------------------------------------------------------------------------
def test_no_cells():
    """
    Checks an edit of no cells gives an empty block and limits nothing.

    """
    values = np.full((2, 3), 0.5)
    result = apply_edit(values, [], [], Operation.ADD, 1.0, unlocked(values), row_sum=1.0)

    assert result.block.shape == (0, 3)
    assert not len(result.limited)


# ----------------------------------------------------------------------------------------------------------------------
def test_column_order_a_to_z():
    """
    Checks the flat column order is A to Z ignoring case, with no depth.

    """
    order, depth = weight_table.column_order(["b", "C", "a"])
    assert list(order) == [2, 0, 1]
    assert not depth.any()


# ----------------------------------------------------------------------------------------------------------------------
def test_column_order_hierarchy():
    """
    Checks the hierarchy column order puts children under their parents with
    their depth, and a column whose parent is not a column at the root.

    """
    # -- root(0) > spine(2) > head(1); arm(3) has a parent which is not a column
    labels = ["root", "head", "spine", "arm"]
    parents = np.array([-1, 2, 0, -1])
    order, depth = weight_table.column_order(labels, parents, flat=False)

    assert list(order) == [0, 2, 1, 3]
    assert list(depth[order]) == [0, 1, 2, 0]


# ----------------------------------------------------------------------------------------------------------------------
def test_column_order_survives_a_loop():
    """
    Checks a parent loop still gives every column once.

    """
    order, _depth = weight_table.column_order(["a", "b"], np.array([1, 0]), flat=False)
    assert sorted(order) == [0, 1]


# ----------------------------------------------------------------------------------------------------------------------
def test_used_columns_ignore_cells_which_do_not_exist():
    """
    Checks used_columns finds columns with weight, ignoring cells marked as
    not available.

    """
    values = np.array([[0.0, 1.0, 0.5]])
    available = np.array([[True, True, False]])

    assert list(weight_table.used_columns(values)) == [False, True, True]
    assert list(weight_table.used_columns(values, available)) == [False, True, False]


# ----------------------------------------------------------------------------------------------------------------------
def test_data_fills_in_what_is_not_given():
    """
    Checks WeightTableData fills in float values, one row group, every cell
    available and no locks, and that locked follows the column locks.

    """
    data = weight_table.WeightTableData(values=[[1, 0]], row_labels=["0"], column_labels=["a", "b"])

    assert data.values.dtype == np.float64
    assert data.row_groups == [("", 0, 1)]
    assert data.available.all()
    assert not data.locked().any()

    data.column_locks[1] = True
    assert list(data.locked()[0]) == [False, True]


# ----------------------------------------------------------------------------------------------------------------------
def test_data_checks_label_counts():
    """
    Checks WeightTableData refuses labels which do not match the values' shape.

    """
    with pytest.raises(ValueError):
        weight_table.WeightTableData(values=[[1, 0]], row_labels=["0"], column_labels=["a"])
