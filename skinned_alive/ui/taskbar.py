"""
How the application shows in the taskbar.
"""
import ctypes
import logging
import sys

log = logging.getLogger(__name__)

# -- What Windows knows the application by
APPLICATION_ID = "SkinnedAlive.SkinnedAliveX"


# ----------------------------------------------------------------------------------------------------------------------
def use_own_taskbar_icon() -> None:
    """
    Makes the taskbar show the icon of the window. Without this Windows takes the
    window to be one of Python's, and shows the icon of that. Call it before creating
    a SkinnedAliveWindow. It does nothing on other systems.

    This is for when Skinned Alive is the whole application. Inside another one
    leave it out, as it is about every window of the process.

    """
    if sys.platform != "win32":
        return

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APPLICATION_ID)
    except (AttributeError, OSError):
        log.exception("The taskbar could not be told about the application")
