import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class SkinningDomain(skinned_alive.Domain):
    """
    How bones move the vertices of a mesh.
    """
    identifier = "skinning"
    label = "Skinning"
    description = "How bones move the vertices of a mesh"
    colour = "#d070cc"
    icon = resources.icon("domain_skinning")
    order = 30
