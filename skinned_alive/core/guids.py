"""
The format of item guids. Every item guid looks like SA_GUID[<uuid4>], so that
an item guid can be told apart from any other uuid a trait stores, and found
anywhere in saved data with GUID_PATTERN.
"""
import re
import uuid

# -- Matches one item guid, anywhere in a string
GUID_PATTERN = re.compile(r"SA_GUID\[[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\]")


# ----------------------------------------------------------------------------------------------------------------------
def make_guid() -> str:
    """
    Makes a new item guid.

    Returns:
        A guid such as SA_GUID[1b4e28ba-2fa1-11d2-883f-0016d3cca427].

    """
    return f"SA_GUID[{uuid.uuid4()}]"


# ----------------------------------------------------------------------------------------------------------------------
def is_guid(value) -> bool:
    """
    Returns True if the value is an item guid, and nothing else.

    Args:
        value: The value to check.

    Returns:
        True if it is a string in the item guid format, False otherwise.

    """
    return isinstance(value, str) and GUID_PATTERN.fullmatch(value) is not None
