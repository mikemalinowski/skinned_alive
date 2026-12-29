import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class CreationDomain(skinned_alive.Domain):
    """
    Making bones, transforms and other items.
    """
    identifier = "creation"
    label = "Creation"
    description = "Making bones, transforms and other items"
    colour = "#9a80dc"
    icon = resources.icon("domain_creation")
    order = 50
