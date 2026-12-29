import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class PaintingDomain(skinned_alive.Domain):
    """
    Changing things with a brush in the viewport.
    """
    identifier = "painting"
    label = "Painting"
    description = "Changing things with a brush in the viewport"
    colour = "#e97a94"
    icon = resources.icon("domain_painting")
    order = 20
    default_tool_activation = "weight_brush"
