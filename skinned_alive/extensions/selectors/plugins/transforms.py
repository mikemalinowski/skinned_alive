"""
Selects whole items which have a transform, such as bones, meshes and
locators. Tools which move, rotate, constrain or parent things read this.
"""
import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class TransformSelection(skinned_alive.SelectionType):
    """
    The "transforms" selection: whole items with a transform trait.
    """
    identifier = "transforms"
    required_traits = ["transform"]
    holds_components = False
