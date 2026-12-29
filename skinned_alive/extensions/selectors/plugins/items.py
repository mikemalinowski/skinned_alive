"""
Selects any whole item, whatever it is. Panels which show or list items read
and change this, as an item such as a skin has no transform and cannot be
clicked in a viewport.
"""
import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class ItemSelection(skinned_alive.SelectionType):
    """
    The "items" selection: whole items of any kind.
    """
    identifier = "items"
    required_traits = []
    holds_components = False

    # -- The most general type there is, so any other plugin with this
    # -- identifier replaces it
    priority = -1000
