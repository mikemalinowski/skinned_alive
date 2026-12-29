import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class SelectionDomain(skinned_alive.Domain):
    """
    Choosing what to work on.
    """
    identifier = "selection"
    label = "Selection"
    description = "Choosing what to work on"
    colour = "#8fcc6c"
    icon = resources.icon("domain_selection")
    order = 10
    default_tool_activation = "select"
