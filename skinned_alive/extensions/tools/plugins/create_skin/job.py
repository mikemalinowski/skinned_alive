"""
Runs something slow in the background.
"""
import threading
from collections.abc import Callable
from typing import Any


# ----------------------------------------------------------------------------------------------------------------------
class Cancelled(Exception):
    """
    Raised inside a job to stop it.
    """


# ----------------------------------------------------------------------------------------------------------------------
class Job:
    """
    One run of a function, which must not touch the scene or any widget. Whoever started
    it looks at is_done from time to time.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, function: Callable[[Callable[[float], None]], Any]):
        """
        Starts it.

        Args:
            function: Given something to call with how much is done, from 0 to 1, gives
                the result.

        """
        self.progress = 0.0
        self.result: Any = None
        self.error: BaseException | None = None
        self._function = function
        self._is_cancelled = threading.Event()

        # -- A daemon, so that closing the app never waits for it
        self._thread = threading.Thread(target=self._run, name="create_skin", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------------------------------------------------------
    def is_done(self) -> bool:
        """
        Says whether it has finished, one way or another.

        Returns:
            True if it has.

        """
        return not self._thread.is_alive()

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Asks it to stop, which it does when it next says how much is done.

        """
        self._is_cancelled.set()

    # ------------------------------------------------------------------------------------------------------------------
    def wait(self) -> None:
        """
        Waits until it has finished.

        """
        self._thread.join()

    # ------------------------------------------------------------------------------------------------------------------
    def _report(self, progress: float) -> None:
        """
        Notes how much is done.

        Args:
            progress: From 0 to 1.

        """
        if self._is_cancelled.is_set():
            raise Cancelled
        self.progress = progress

    # ------------------------------------------------------------------------------------------------------------------
    def _run(self) -> None:
        """
        Runs the function, on the thread.

        """
        try:
            self.result = self._function(self._report)
        except Exception as error:
            self.error = error
