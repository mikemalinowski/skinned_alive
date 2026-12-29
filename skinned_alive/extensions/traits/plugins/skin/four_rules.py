"""
The Skin Trait's Four Rules, which every change to the weights of a skin follows:

    1. Locks: a locked weight never changes.
    2. Redistribution: when a weight is set, the other unlocked weights of the
       vertex absorb the difference, in proportion to what they had. Where locks
       leave too little room, what is set is scaled down to fit.
    3. Influence limit: a vertex over the limit loses its smallest unlocked
       weights, which are shared among the rest. When only locked weights are
       left to drop, it stays over the limit.
    4. Normalisation: the weights of a vertex add up to one. This follows from
       rules 2 and 3.

This is only the sums. SkinTrait owns the rules: it knows what is locked and what
the limit is, and is the only thing which should call this. The rules are written
out in docs/developer-documentation/plugins/traits/skin.html.
"""
import numpy as np
from numpy.typing import NDArray

# -- A vertex whose weights are this close to adding up to one does add up to one
SUM_TOLERANCE = 1e-5

# -- A change to a weight which is this small is only rounding
CHANGE_TOLERANCE = 1e-6


# ----------------------------------------------------------------------------------------------------------------------
def weights_following_four_rules(
    current: NDArray[np.float32],
    values: NDArray[np.float32],
    is_set: NDArray[np.bool_],
    locked: NDArray[np.bool_],
    influence_limit: int,
    sums_to_one: bool = True,
) -> NDArray[np.float32]:
    """
    Works out the weights some vertices have once some of them are set. Every
    array has one row per vertex and one column per bone.

    A layer whose total means something, such as a transparent one, only
    follows the first rule in full. Its other weights are scaled down when a
    vertex would go over one, but are never scaled up, and an edit which would
    take a vertex over the influence limit leaves that vertex as it was.

    Args:
        current: The weights now. Not changed.
        values: The new weights, which are only used where is_set is True.
        is_set: Which weights are being set.
        locked: Which weights are locked.
        influence_limit: How many bones may have weight on a vertex.
        sums_to_one: Whether the weights of each vertex must add up to one.

    Returns:
        A new float32 array of weights.

    """
    before = np.asarray(current, dtype=np.float64)

    # -- Every weight is either locked, being set, or free to absorb the difference
    is_set = is_set & ~locked
    is_free = ~is_set & ~locked

    # -- Rule 1: the locked weights take their share first, and the rest is what
    # -- there is to give out
    locked_weights = np.where(locked, before, 0.0)
    room = np.maximum(1.0 - locked_weights.sum(axis=1), 0.0)

    # -- Rule 2
    unlocked = _redistributed(
        set_weights=np.where(is_set, np.clip(values, 0.0, 1.0), 0.0),
        free_weights=np.where(is_free, before, 0.0),
        room=room,
        sums_to_one=sums_to_one,
    )

    # -- Rule 3
    if sums_to_one:
        unlocked = _within_influence_limit(
            weights=unlocked,
            is_set=is_set,
            room=room,
            locked_counts=np.count_nonzero(locked_weights, axis=1),
            influence_limit=influence_limit,
        )

    result = (locked_weights + unlocked).astype(np.float32)

    # -- Nothing was given any weight, such as when the only bone of a vertex is
    # -- set to zero, so there is nothing to scale and the vertex stays as it was
    keeps = np.zeros(len(result), dtype=bool)
    if sums_to_one:
        keeps |= (room > SUM_TOLERANCE) & ~unlocked.any(axis=1)
    else:
        counts = np.count_nonzero(result, axis=1)
        keeps |= (counts > influence_limit) & (counts > np.count_nonzero(current, axis=1))

    # -- Rounding is not a change, so that it is never recorded as one
    is_same = (np.abs(result - before) <= CHANGE_TOLERANCE) & ((result > 0.0) == (before > 0.0))
    keeps |= is_same.all(axis=1)

    # -- Locked weights are copied, so they are exactly as they were
    return np.where(locked | keeps[:, np.newaxis], current, result).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
def limited_weights(
    weights: NDArray[np.float32],
    locked: NDArray[np.bool_],
    influence_limit: int,
) -> NDArray[np.float32]:
    """
    Applies the third rule alone. A vertex over the influence limit loses its
    smallest unlocked weights to its largest, so what it adds up to stays the same.

    Args:
        weights: The weights, with one row per vertex and one column per bone. Not
            changed.
        locked: Which weights are locked.
        influence_limit: How many bones may have weight on a vertex.

    Returns:
        A new float32 array of weights.

    """
    locked_weights = np.where(locked, weights, 0.0)
    unlocked = np.where(locked, 0.0, weights).astype(np.float64)
    limited = _within_influence_limit(
        weights=unlocked,
        is_set=np.zeros(unlocked.shape, dtype=bool),
        room=unlocked.sum(axis=1),
        locked_counts=np.count_nonzero(locked_weights, axis=1),
        influence_limit=influence_limit,
    )
    return np.where(locked, weights, limited).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
def _redistributed(
    set_weights: NDArray[np.float64],
    free_weights: NDArray[np.float64],
    room: NDArray[np.float64],
    sums_to_one: bool,
) -> NDArray[np.float64]:
    """
    Fits what is being set into the room there is, and scales the free weights
    to fill what is left of it.

    Args:
        set_weights: The weights being set, and zero elsewhere.
        free_weights: The weights which are neither set nor locked, and zero
            elsewhere.
        room: What the locked weights of each vertex leave.
        sums_to_one: Whether the room of each vertex must be filled.

    Returns:
        The unlocked weights, and zero elsewhere.

    """
    set_sums = set_weights.sum(axis=1)
    free_sums = free_weights.sum(axis=1)

    # -- Free weights which are only rounding must not grow to fill the room
    if sums_to_one:
        free_sums = np.where(free_sums > CHANGE_TOLERANCE, free_sums, 0.0)
        free_weights = np.where(free_sums[:, np.newaxis] > 0.0, free_weights, 0.0)

    # -- What is set may have no more than there is room for. With no free weights
    # -- to fill the rest of the room, it grows to fill it instead.
    needs_scaling = set_sums > room + SUM_TOLERANCE
    if sums_to_one:
        needs_scaling |= (free_sums == 0.0) & (set_sums < room - SUM_TOLERANCE)
    set_scales = _ratios(
        numerators=room,
        denominators=set_sums,
        where=needs_scaling,
    )

    # -- The free weights share what is left, in proportion to what they had
    left_over = np.maximum(room - set_sums, 0.0)
    free_scales = _ratios(
        numerators=left_over,
        denominators=free_sums,
        where=free_sums > 0.0,
    )
    if not sums_to_one:
        free_scales = np.minimum(free_scales, 1.0)

    return set_weights * set_scales + free_weights * free_scales


# ----------------------------------------------------------------------------------------------------------------------
def _within_influence_limit(
    weights: NDArray[np.float64],
    is_set: NDArray[np.bool_],
    room: NDArray[np.float64],
    locked_counts: NDArray[np.intp],
    influence_limit: int,
) -> NDArray[np.float64]:
    """
    Drops the smallest weights of each vertex which is over the limit. What they
    had goes to the free weights which are left, in proportion, so that what was
    set stays as it was asked for. With no free weights left it goes to those.

    Args:
        weights: The unlocked weights, and zero elsewhere.
        is_set: Which weights were set.
        room: What the locked weights of each vertex leave.
        locked_counts: How many locked weights each vertex has which are not zero.
        influence_limit: How many bones may have weight on a vertex.

    Returns:
        The unlocked weights, and zero elsewhere.

    """
    # -- One unlocked weight always stays while there is room for it, even over
    # -- the limit, as the locked weights cannot take what it has
    allowed = np.maximum(influence_limit - locked_counts, (room > SUM_TOLERANCE).astype(np.intp))
    over = np.flatnonzero(np.count_nonzero(weights, axis=1) > allowed)
    if not len(over):
        return weights

    # -- Rank the weights of each vertex, the largest first, and drop the last ones
    kept = weights[over]
    ranks = np.empty(kept.shape, dtype=np.intp)
    np.put_along_axis(
        ranks,
        np.argsort(-kept, axis=1, kind="stable"),
        np.arange(kept.shape[1])[np.newaxis, :],
        axis=1,
    )
    kept[ranks >= allowed[over, np.newaxis]] = 0.0

    result = weights.copy()
    result[over] = _redistributed(
        set_weights=np.where(is_set[over], kept, 0.0),
        free_weights=np.where(is_set[over], 0.0, kept),
        room=room[over],
        sums_to_one=True,
    )
    return result


# ----------------------------------------------------------------------------------------------------------------------
def _ratios(
    numerators: NDArray[np.float64],
    denominators: NDArray[np.float64],
    where: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """
    Divides one number per vertex by another, to scale the weights of each by.

    Args:
        numerators: What to divide.
        denominators: What to divide by.
        where: Which to divide. The others are given as one, as are those which
            would be divided by zero.

    Returns:
        The ratios as a single column.

    """
    ratios = np.ones(len(numerators))
    np.divide(
        numerators,
        denominators,
        out=ratios,
        where=where & (denominators > 0.0),
    )
    return ratios[:, np.newaxis]
