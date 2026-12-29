"""
Turns what Qt saves about a window into text and back, as preferences are stored
as JSON.
"""
from Qt import QtCore


# ----------------------------------------------------------------------------------------------------------------------
def to_text(data: QtCore.QByteArray) -> str:
    """
    Turns what Qt saved into text.

    Args:
        data: The bytes.

    Returns:
        The text.

    """
    return bytes(data.toBase64()).decode("ascii")


# ----------------------------------------------------------------------------------------------------------------------
def from_text(text: str) -> QtCore.QByteArray:
    """
    Turns text from to_text back into what Qt saved.

    Args:
        text: The text.

    Returns:
        The bytes.

    """
    return QtCore.QByteArray.fromBase64(text.encode("ascii"))
