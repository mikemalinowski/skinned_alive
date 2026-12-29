import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class TransformationDomain(skinned_alive.Domain):
    """
    Moving, rotating and scaling.
    """
    identifier = "transformation"
    label = "Transformation"
    description = "Moving, rotating and scaling"
    colour = "#e3aa65"
    icon = resources.icon("domain_transformation")
    order = 40
    default_tool_activation = "move"
