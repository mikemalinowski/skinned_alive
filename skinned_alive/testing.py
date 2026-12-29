"""
Helpers for testing traits. The main one is check_undo, which tells a plugin author
whether the undo of their trait puts everything back.

    from skinned_alive.testing import check_undo

    def test_rename():
        bone = skinned_alive.Scene().add_item("bone")
        check_undo(lambda: bone.set_name("arm"), bone)
"""
import types
import weakref

import numpy as np
import signalling

from .core.history import undo_stack
from .core.item import Item
from .lib.types.transform import _Value

# -- Attributes which are worked out from others, and so are not expected to be
# -- the same after an undo until they are next asked for
_DERIVED = {
    "_item_reference",
    "_world_matrix",
    "_matrix_cache",
    "_topology_cache",
    "_resolved_weights",
    "_stale_vertices",
    "_blended_matrices",
    "_deformed_data",
    # -- A deformer stack's staleness, and the signals it listens to for it
    "_evaluation_dirty",
    "_evaluation_signals",
    # -- A skin keeps listening to bones it has had, in case an undo brings them back
    "_watched_bones",
    # -- The scene a trait belongs to, which is where it lives rather than state
    "_scene",
}


# ----------------------------------------------------------------------------------------------------------------------
def check_undo(action, *items, repeats=2):
    """
    Runs the action, then undoes and redoes it the given number of times. After
    every undo, all of the given items (and everything below them) must be
    exactly as they were before the action, and after every redo exactly as they
    were after it.

    Raises an AssertionError naming the item, trait and attribute which is wrong.

    Args:
        action: A callable taking no arguments which makes the change to test.
        *items: The items to compare, along with everything below them.
        repeats: How many times to undo and redo.

    Returns:
        The number of undo steps the action added.

    """
    # -- Record the state and the size of the history before the action
    stack = undo_stack()
    before = snapshot(*items)
    steps = len(stack.undo_labels)

    action()

    after = snapshot(*items)
    added = len(stack.undo_labels) - steps

    # -- Step back and forth over everything the action added, checking the
    # -- state each time
    for _ in range(repeats):
        stack.undo(added)
        _compare(expected=before, actual=snapshot(*items), after="undo")
        stack.redo(added)
        _compare(expected=after, actual=snapshot(*items), after="redo")

    return added


# ----------------------------------------------------------------------------------------------------------------------
def add_to_stack(mesh, deformer):
    """
    Adds a deformer to the deformer stack of a mesh, which is made if it has
    none.

    Args:
        mesh: The mesh item.
        deformer: The deformer item, such as a skin.

    Returns:
        The deformer stack item.

    """
    stack = next(
        (
            child
            for child in mesh.children()
            if child.has_trait("deformer_stack")
        ),
        None,
    )
    if stack is None:
        stack = mesh.scene().add_item("deformer_stack")
        stack.set_parent(parent=mesh)
    stack.add_deformer(deformer=deformer)
    return stack


# ----------------------------------------------------------------------------------------------------------------------
def snapshot(*items):
    """
    Returns the state of the given items, and of everything below them, in a
    form which can be compared. Derived data such as caches is left out.

    Args:
        *items: The items to take the state of.

    Returns:
        {id(item): (repr(item), {trait identifier: frozen attributes})}.

    """
    state = {}
    pending = list(items)
    while pending:
        item = pending.pop()

        # -- An item can be reached more than once, such as when both it and
        # -- its parent were given
        if id(item) in state:
            continue

        state[id(item)] = (
            repr(item),
            {
                trait.identifier: _freeze_attributes(trait=trait)
                for trait in item._traits
            },
        )

        if item.has_trait("hierarchical"):
            pending.extend(item.trait("hierarchical").children())
    return state


# ----------------------------------------------------------------------------------------------------------------------
def _freeze_attributes(trait):
    """
    Freezes the attributes of a trait, leaving out derived data and signals.

    Args:
        trait: The trait to freeze.

    Returns:
        {attribute name: frozen value}.

    """
    return {
        name: _freeze(value)
        for name, value in vars(trait).items()
        if name not in _DERIVED and not isinstance(value, (signalling.Signal, signalling.WeakSignal))
    }


# ----------------------------------------------------------------------------------------------------------------------
def _freeze(value):
    """
    Returns a copy of the value which can be compared, where items are compared
    by identity rather than by their contents.

    Args:
        value: The value to freeze.

    Returns:
        A hashable, comparable form of the value.

    """
    if isinstance(value, Item):
        return ("item", id(value))

    # -- Weak references are links rather than contents, and parameters link
    # -- to each other both ways, so other objects are compared by identity
    if isinstance(value, weakref.ref):
        target = value()
        if target is None or isinstance(target, (Item, types.MethodType)):
            return ("weakref", _freeze(target))
        return ("weakref", type(target).__name__, id(target))

    # -- A bound method is made afresh each time it is looked up, so compare
    # -- what it is bound to and which function it calls
    if isinstance(value, types.MethodType):
        return ("method", id(value.__self__), value.__func__.__qualname__)

    # -- Value types such as Matrix4 compare by their numbers
    if isinstance(value, _Value):
        return (type(value).__name__, value.raw().tobytes())

    if isinstance(value, np.ndarray):
        return ("array", value.shape, str(value.dtype), value.tobytes())

    if isinstance(value, dict):
        entries = tuple(
            (key, _freeze(entry))
            for key, entry in value.items()
        )
        return ("dict", entries)

    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze(entry)
            for entry in value
        )

    # -- The order of a set means nothing, and a WeakSet makes a new reference
    # -- each time something is added, so only what is in them is compared
    if isinstance(value, (set, frozenset, weakref.WeakSet)):
        entries = frozenset(
            _freeze(entry)
            for entry in value
        )
        return ("set", entries)

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    # -- Any other object, such as a layer or a parameter, is compared by
    # -- identity and its attributes, leaving out derived data and signals as
    # -- for a trait
    if hasattr(value, "__dict__"):
        attributes = tuple(
            (name, _freeze(entry))
            for name, entry in vars(value).items()
            if name not in _DERIVED and not isinstance(entry, (signalling.Signal, signalling.WeakSignal))
        )
        return (type(value).__name__, id(value), attributes)

    return repr(value)


# ----------------------------------------------------------------------------------------------------------------------
def _compare(expected, actual, after):
    """
    Raises an AssertionError describing the first difference between two
    snapshots, if there is one.

    Args:
        expected: The snapshot the state should match.
        actual: The snapshot taken now.
        after: "undo" or "redo", for the message.

    """
    if expected == actual:
        return

    # -- Look for the first item, trait and attribute which differs, so the
    # -- error says exactly what is wrong
    for key in expected.keys() | actual.keys():
        if key not in expected or key not in actual:
            raise AssertionError(f"After {after}, the items below those given are not the same")

        name, traits = expected[key]
        actual_traits = actual[key][1]
        for identifier, attributes in traits.items():
            for attribute, value in attributes.items():
                if actual_traits[identifier].get(attribute) != value:
                    raise AssertionError(
                        f"After {after}, {identifier}.{attribute} of {name} is not the same.\n"
                        f"    expected: {value!r}\n"
                        f"    actual:   {actual_traits[identifier].get(attribute)!r}"
                    )

    raise AssertionError(f"After {after}, the items are not the same")
