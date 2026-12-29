import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class BoneTrait(skinned_alive.ItemTrait):
    """
    Marks an item as a bone. A bone is a named transform within the hierarchy,
    and holds no data of its own.
    """

    identifier = 'bone'
    icon = resources.icon("bone")

    required_traits = [
        "hierarchical",
        "transform",
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Creates the bone trait.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(BoneTrait, self).__init__(*args, **kwargs)
