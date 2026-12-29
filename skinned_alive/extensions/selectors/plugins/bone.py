"""
Selects whole bones. Tools which work on bones, such as those which move,
rotate or parent them, read this.
"""
import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class BoneSelection(skinned_alive.SelectionType):
    """
    The "bones" selection: whole items with a bone trait.
    """
    identifier = "bones"
    required_traits = ["bone"]
    holds_components = False
    priority = 2

