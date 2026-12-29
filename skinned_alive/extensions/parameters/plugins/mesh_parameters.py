import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class MeshParameter(skinned_alive.Parameter):
    """
    Holds the data of a mesh.
    """
    identifier = "mesh"
    of_type = skinned_alive.lib.types.MeshData
