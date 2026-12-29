"""
Looks after the folder where files are left for the other application, and by it.
"""
import os
import time

from . import protocol

# -- A file which nothing took is removed after this long, in seconds
KEPT_FOR = 60 * 60


# ----------------------------------------------------------------------------------------------------------------------
def remove_old_files() -> None:
    """
    Removes the files which nothing took, such as when the application was closed.

    """
    for entry in os.scandir(protocol.exchange_folder()):
        if not protocol.REQUEST_PATTERN.fullmatch(entry.name.partition(".")[0]):
            continue
        try:
            if time.time() - entry.stat().st_mtime > KEPT_FOR:
                os.remove(entry.path)
        except OSError:
            # -- It was taken just now, or is still being read
            continue
