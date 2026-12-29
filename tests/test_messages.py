"""
What a tool says to the user: that it is logged, and shown over the viewports for a
while.
"""
import logging
import pathlib
import subprocess
import sys

import pytest

offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive.application import _log
from skinned_alive.extensions.hud.plugins import messages as messages_plugin

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def element(app, monkeypatch):
    """
    Gives the hud element which shows messages, with a clock the test sets.

    Args:
        app: The app.
        monkeypatch: Replaces the clock.

    Returns:
        The app, the element and a list holding the time.

    """
    now = [100.0]
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(900, 400)))
    element = viewport.hud.element("messages")
    monkeypatch.setattr(sys.modules[type(element).__module__].time, "perf_counter", lambda: now[0])
    return app, viewport, element, now


# ----------------------------------------------------------------------------------------------------------------------
def test_a_message_from_a_tool_is_shown_and_logged(element):
    """
    A tool only makes one call. It reaches the view, the signal and the log.

    """
    app, viewport, shown, now = element
    heard = []
    app.message_sent.connect(heard.append)

    app.tool("vertex_locks").send_message(
        text="Select at least one vertex é",
        kind=KINDS.REFUSAL,
    )

    assert shown.message().text == "Select at least one vertex é"
    assert heard[0].source == "vertex_locks"
    last = pathlib.Path(app.log_path()).read_text(encoding="utf8").splitlines()[-1]
    assert last[8:] == "  WARNING  vertex_locks     Select at least one vertex é"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_message_can_be_only_logged(element):
    """
    One for the log does not replace what is shown.

    """
    app, viewport, shown, now = element
    app.send_message(text="Seen", kind=KINDS.PARTIAL)
    app.send_message(text="Only logged", in_view=False)
    assert shown.message().text == "Seen"
    assert "Only logged" in pathlib.Path(app.log_path()).read_text(encoding="utf8")


# ----------------------------------------------------------------------------------------------------------------------
def test_a_message_fades(element):
    """
    It stays, fades and goes, and is in the middle of the bottom while it does. A
    refusal stays for longer than a success.

    """
    app, viewport, shown, now = element
    app.send_message(text="Smoothed 12 vertices")
    viewport.canvas.draw()
    assert shown.text.material.opacity == 1.0
    left, top = viewport.hud.position(shown)
    width, height = shown.size()
    assert left + width / 2 == pytest.approx(450, abs=2)
    assert 300 < top < 400 - height

    now[0] += messages_plugin.SECONDS[KINDS.SUCCESS] + messages_plugin.FADE_SECONDS / 2
    shown.request_update()
    viewport.canvas.draw()
    assert 0.3 < shown.text.material.opacity < 0.7

    now[0] += messages_plugin.FADE_SECONDS
    assert shown.message() is None

    app.send_message(text="No", kind=KINDS.REFUSAL)
    now[0] += messages_plugin.SECONDS[KINDS.SUCCESS] + messages_plugin.FADE_SECONDS
    assert shown.message().text == "No"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_long_message_stays_clear_of_the_sides(element):
    """
    It wraps rather than going under the camera control.

    """
    app, viewport, shown, now = element
    app.send_message(text="Nothing could be done with any of the vertices " * 5)
    viewport.canvas.draw()
    viewport.canvas.draw()
    assert shown.size()[0] <= 900 - 2 * messages_plugin.SIDE_ROOM
    assert shown.size()[1] > 2 * messages_plugin.FONT_SIZE


# ----------------------------------------------------------------------------------------------------------------------
def test_a_closed_viewport_is_left_alone(app):
    """
    Sending a message after a viewport is closed does nothing to it.

    """
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(300, 200)))
    app.remove_viewport(viewport)
    app.send_message(text="Fine")


# ----------------------------------------------------------------------------------------------------------------------
def test_errors_go_in_the_log(app):
    """
    What any module of the package logs is in the file with its traceback, and
    the root logger is left alone.

    """
    try:
        raise ValueError("a broken plugin")
    except ValueError:
        logging.getLogger("skinned_alive.viewport.hud").exception("It failed")

    text = pathlib.Path(app.log_path()).read_text(encoding="utf8")
    assert "ERROR    hud              It failed" in text
    assert "ValueError: a broken plugin" in text
    assert not any(
        isinstance(handler, logging.FileHandler) and handler.baseFilename == app.log_path()
        for handler in logging.getLogger().handlers
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_old_logs_are_removed(tmp_path):
    """
    Only the newest are kept, and other files are never touched.

    """
    for day in range(1, 16):
        (tmp_path / f"skinned_alive_2026-01-{day:02}_10-00-00_1.log").write_text("")
    (tmp_path / "notes.log").write_text("")
    _log._remove_old_files(folder=str(tmp_path))
    names = sorted(path.name for path in tmp_path.iterdir())
    assert len(names) == _log.KEPT_FILES + 1
    assert names[0] == "notes.log"
    assert names[1].startswith("skinned_alive_2026-01-06")


# ----------------------------------------------------------------------------------------------------------------------
def test_uncaught_errors_are_logged_once(tmp_path):
    """
    An error which nothing caught is in the log and is still printed, once.

    """
    code = (
        "import skinned_alive\n"
        "from skinned_alive.application import log_uncaught_errors\n"
        "app = skinned_alive.App()\n"
        "log_uncaught_errors(); log_uncaught_errors()\n"
        "print(app.log_path(), flush=True)\n"
        "app.scene().add_item('not a trait')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYSCRIBBLE_STORAGE_DIR": str(tmp_path)},
    )
    log_text = pathlib.Path(result.stdout.splitlines()[0]).read_text(encoding="utf8")
    assert pathlib.Path(result.stdout.splitlines()[0]).is_relative_to(tmp_path)
    assert log_text.count("Traceback") == 1
    assert result.stderr.count("Traceback") == 1
