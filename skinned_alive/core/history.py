"""
The undo history of skinned_alive. Plugins use these rather than the undo library
directly, so that everything records onto the same history.

A trait method becomes undoable by returning a pair, (result for the caller,
undo_data), and attaching an undoer which takes the same arguments plus
undo_data:

    @skinned_alive.undoable("Rename")
    def set_name(self, name):
        if name == self._name:
            return True, skinned_alive.IgnoreUndo

        original_name = self._name
        self._name = name
        self.changed.emit()
        return True, original_name

    @set_name.undoer
    def undo_set_name(self, name, undo_data):
        self._name = undo_data
        self.changed.emit()

Rules for undoers:

    * Only revert what the function changed directly. Any undoable calls it made,
      on this trait or any other, are undone for you before the undoer runs.
    * Make direct changes before the undoable calls that build on them.
    * Emit the same signals as the function, so that listeners update on undo.
    * undo_data must not change afterwards, so store a copy of anything which is
      edited in place, such as a list or a numpy array.

Steps hold the trait's item alive for as long as they are in the history, so an
undo never finds that its item has been garbage collected.
"""
import undostack as _undo

from ..extensions.traits.base import ItemTrait

_stack = _undo.get_stack("skinned_alive")
_stack.max_depth = 150

# -- Return this as the undo_data when a call changed nothing directly. No step is
# -- added for it, although any undoable calls it made are still recorded.
#
# -- This is not a way to keep changes out of the history. For that, see
# -- undo_suspended.
IgnoreUndo = _undo.Ignore

# -- Raised when an undo or redo fails part way through, after the history has
# -- been cleared
UndoError = _undo.UndoError


# ----------------------------------------------------------------------------------------------------------------------
def undo_stack():
    """
    Returns the undo stack, for undo and redo buttons and the like. It gives the
    labels of the history (undo_label, undo_labels), whether there is anything to
    undo (can_undo, can_redo), listeners which are told about every change
    (add_listener), and whether there are unsaved changes (mark_clean, is_dirty).

    Returns:
        The skinned_alive undo stack.

    """
    return _stack


# ----------------------------------------------------------------------------------------------------------------------
def undoable(label=""):
    """
    Decorates a method so that it can be undone. It must return a pair, (result
    for the caller, undo_data), and have an undoer attached with .undoer. See the
    top of this module for an example and the rules for undoers.

    Args:
        label: The name of the step, as shown in an undo menu.

    Returns:
        The decorator.

    """
    return _stack.undoable(label=label, keep_alive=_owning_item)


# ----------------------------------------------------------------------------------------------------------------------
def undo_chunk(label=""):
    """
    Groups everything recorded inside it into one undo step. It can be used as a
    context manager or as a decorator, and is for code which only calls other
    undoable methods and changes nothing directly:

        with skinned_alive.undo_chunk("Align bones"):
            for bone in bones:
                bone.set_position(target)

    Args:
        label: The name of the step, as shown in an undo menu.

    Returns:
        The chunk, to use as a context manager or a decorator.

    """
    return _stack.chunk(label=label)


# ----------------------------------------------------------------------------------------------------------------------
def undo_suspended():
    """
    Records nothing inside it. This is for changes which do not belong in the
    history, such as a bone being moved temporarily and then moved back, or data
    being calculated from other data.

    Nothing inside it can be undone, so whatever it changes must still leave the
    history making sense afterwards.

    Returns:
        A context manager which suspends recording while it is active.

    """
    return _stack.suspended()


# ----------------------------------------------------------------------------------------------------------------------
def undo(count=1):
    """
    Undoes the given number of steps.

    Args:
        count: How many steps to undo.

    """
    _stack.undo(count=count)


# ----------------------------------------------------------------------------------------------------------------------
def redo(count=1):
    """
    Redoes the given number of steps.

    Args:
        count: How many steps to redo.

    """
    _stack.redo(count=count)


# ----------------------------------------------------------------------------------------------------------------------
def _owning_item(args):
    """
    Returns the item of the trait an undoable method was called on. A trait only
    holds its item weakly, so the step holds it to keep it alive.

    Args:
        args: The positional arguments the undoable method was called with.

    Returns:
        The trait's item, or None if the first argument is not a trait.

    """
    trait = args[0] if args else None
    return trait.item() if isinstance(trait, ItemTrait) else None
