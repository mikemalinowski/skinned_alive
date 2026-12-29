"""
Launches Skinned Alive as an application of its own:

    python -m skinned_alive
"""
import sys

import qtility

from skinned_alive import ui
from skinned_alive.ui.widgets.main_window import SkinnedAliveWindow


# ----------------------------------------------------------------------------------------------------------------------
def main() -> int:
    """
    Opens the main window, and runs until it is closed.

    Returns:
        The exit code of the application.

    """
    qt_application = qtility.app.get()

    # -- These are about the whole process, so they come before any window is made
    ui.draw_to_screen()
    ui.use_own_taskbar_icon()

    # -- Making the window is what takes the time, so there is something to look at
    splash_screen = ui.show_splash_screen()
    window = SkinnedAliveWindow()
    window.show()
    splash_screen.finish(window)

    return qt_application.exec()


if __name__ == "__main__":
    sys.exit(main())
