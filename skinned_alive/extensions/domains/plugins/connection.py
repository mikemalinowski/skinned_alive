import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class ConnectionDomain(skinned_alive.Domain):
    """
    Working along with other applications.
    """
    identifier = "connection"
    label = "Connection"
    description = "Working along with Maya and Blender"
    colour = "#b4bac6"
    icon = resources.icon("domain_connection")
    order = 70
