"""
Ways of finding items related to the one a drawable draws. Only what the scene
itself is made of belongs here. What belongs to a feature, such as finding the
skins of a mesh, is in that feature's library (skinned_alive.library).
"""
from typing import Any


# ----------------------------------------------------------------------------------------------------------------------
def deformer_stacks_of(item: Any) -> list[Any]:
    """
    Gives the deformer stacks which deform a mesh: its children with a
    deformer_stack trait.

    Args:
        item: The mesh item.

    Returns:
        The deformer stack items, in child order.

    """
    if not item.has_trait("hierarchical"):
        return []

    return [
        child
        for child in item.children()
        if child.has_trait("deformer_stack")
    ]
