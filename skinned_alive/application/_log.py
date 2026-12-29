"""
The log file. Each session has its own, in a logs folder beside the preferences,
and only the last few are kept:

    14:32:07  INFO     mirror_weights   Mirrored 1,204 vertices
    14:32:31  WARNING  match            No target is set

Everything logged by skinned_alive goes in it, so a module only has to use
logging.getLogger(__name__). Only our own logger is changed and never the root
one, as this may be running inside another application.
"""
import datetime
import glob
import logging
import os
import sys
import traceback
from types import TracebackType

import scribble

# -- Every logger of the package is below this one
LOGGER_NAME = "skinned_alive"

# -- How many sessions to keep, counting this one
KEPT_FILES = 10

LINE_FORMAT = "%(asctime)s  %(levelname)-8s %(source)-16s %(message)s"
TIME_FORMAT = "%H:%M:%S"

FILE_PREFIX = "skinned_alive_"


# ----------------------------------------------------------------------------------------------------------------------
class _LogFile:
    """
    The log file of this process, which is one session.
    """

    # -- The path of the file, or None until logging has started
    path: str | None = None

    # -- True once errors which nothing caught are logged too
    logs_uncaught_errors = False


# ----------------------------------------------------------------------------------------------------------------------
class _SourceFormatter(logging.Formatter):
    """
    Writes where a line came from: what the message says, such as the
    identifier of a tool, or otherwise the module which logged it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def format(self, record: logging.LogRecord) -> str:
        """
        Gives the text of a record.

        Args:
            record: The record.

        Returns:
            The text, which may be over several lines.

        """
        if not hasattr(record, "source"):
            record.source = record.name.rpartition(".")[2]
        return super().format(record)


# ----------------------------------------------------------------------------------------------------------------------
def start_log_file() -> None:
    """
    Starts writing the log to a file, the first time this is called. When the
    file can not be made, there is no log and everything else still works.

    """
    if _LogFile.path is not None:
        return

    folder = os.path.join(scribble.STORAGE_DIRECTORY, "logs")
    now = datetime.datetime.now()

    # -- The process is in the name, so that two copies of the application which
    # -- start together never share a file
    path = os.path.join(folder, f"{FILE_PREFIX}{now:%Y-%m-%d_%H-%M-%S}_{os.getpid()}.log")
    logger = logging.getLogger(LOGGER_NAME)
    try:
        os.makedirs(folder, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError:
        logger.exception("The log file could not be made")
        return

    _LogFile.path = path
    handler.setFormatter(_SourceFormatter(fmt=LINE_FORMAT, datefmt=TIME_FORMAT))
    if not logging.getLogger().handlers and logging.lastResort is not None:
        # -- Python stops printing warnings once a logger has a handler
        logger.addHandler(logging.lastResort)
    logger.addHandler(handler)

    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    logger.info("Started on %s", f"{now:%Y-%m-%d}", extra={"source": "log"})
    _remove_old_files(folder=folder)


# ----------------------------------------------------------------------------------------------------------------------
def log_path() -> str | None:
    """
    Gives the log file of this session.

    Returns:
        The path, or None when there is none.

    """
    return _LogFile.path


# ----------------------------------------------------------------------------------------------------------------------
def log_uncaught_errors() -> None:
    """
    Logs the errors which nothing catches, such as one in a tool when its button
    is clicked. Only those which went through our own code are logged, and they
    are still printed as before.

    """
    if _LogFile.logs_uncaught_errors:
        return
    _LogFile.logs_uncaught_errors = True
    previous_hook = sys.excepthook
    package_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def on_error(error_type: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        """
        Logs an error, and then does whatever was done before.

        Args:
            error_type: The class of the error.
            error: The error.
            trace: Where it was raised.

        """
        is_ours = any(
            os.path.abspath(frame.filename).startswith(package_folder)
            for frame in traceback.extract_tb(trace)
        )
        if is_ours and issubclass(error_type, Exception):
            _log_to_file_only(error_type=error_type, error=error, trace=trace)
        previous_hook(error_type, error, trace)

    sys.excepthook = on_error


# ----------------------------------------------------------------------------------------------------------------------
def _log_to_file_only(error_type: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
    """
    Writes an error to the file. It is about to be printed, so it does not go to
    the other handlers.

    Args:
        error_type: The class of the error.
        error: The error.
        trace: Where it was raised.

    """
    logger = logging.getLogger(LOGGER_NAME)
    record = logger.makeRecord(
        name=logger.name,
        level=logging.ERROR,
        fn="",
        lno=0,
        msg="An error was not caught",
        args=(),
        exc_info=(error_type, error, trace),
    )
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == os.path.abspath(_LogFile.path or ""):
            handler.handle(record)


# ----------------------------------------------------------------------------------------------------------------------
def _remove_old_files(folder: str) -> None:
    """
    Removes the oldest log files, leaving the last few. One which another copy
    of the application is still writing to may not be removable, and is left.

    Args:
        folder: The folder they are in.

    """
    # -- The date is in the name, so they sort from the oldest to the newest
    paths = sorted(glob.glob(os.path.join(glob.escape(folder), f"{FILE_PREFIX}*.log")))
    for path in paths[:-KEPT_FILES]:
        try:
            os.remove(path)
        except OSError:
            continue
