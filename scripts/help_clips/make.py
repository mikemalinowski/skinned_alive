"""
Draws the clips of the built in help pages, and puts each in the folder of its page:

    .\\venv\\Scripts\\python.exe scripts\\help_clips\\make.py
    .\\venv\\Scripts\\python.exe scripts\\help_clips\\make.py flood_curve seam_copy

Run it again after a change to the heat ramp, the colour of a domain, or an icon, as the
clips use the ones the application has.

With --sheets and a folder it writes a picture of moments from each clip there instead,
which is a quick way to look at them all.
"""
import argparse
import concurrent.futures
import os
import sys
import tempfile

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [FOLDER, os.path.dirname(os.path.dirname(FOLDER))]

# -- The clips look the same whatever the preferences of the user are, and the scenes which
# -- film a viewport change some. This has to come before anything imports scribble.
os.environ["PYSCRIBBLE_STORAGE_DIR"] = tempfile.mkdtemp(prefix="skinned_alive_clips_")

import numpy as np  # noqa: E402
from PySide6 import QtGui  # noqa: E402

from skinned_alive.extensions.help.base import BUILT_IN_FOLDER  # noqa: E402

import connection_scenes  # noqa: E402, F401
import creation_scenes  # noqa: E402, F401
import painting_scenes  # noqa: E402, F401
import skinning_scenes  # noqa: E402, F401
import thickness_scenes  # noqa: E402, F401
import transform_scenes  # noqa: E402, F401
import viewport_scenes  # noqa: E402, F401
import weight_scenes  # noqa: E402, F401
from canvas import Canvas  # noqa: E402
from scenes import SCENES, Scene  # noqa: E402
from webp import write_webp  # noqa: E402

# -- How long each picture shows for
MILLISECONDS = 40

# -- How many clips are drawn at once. Each takes one core.
PROCESSES = 8


# ----------------------------------------------------------------------------------------------------------------------
def picture(scene: Scene, time: float) -> np.ndarray:
    """
    Draws one picture of a clip.

    Args:
        scene: The clip.
        time: The time, in seconds.

    Returns:
        Its pixels.

    """
    canvas = Canvas(domain=scene.domain)
    scene.draw(canvas=canvas, time=time)
    return canvas.pixels()


# ----------------------------------------------------------------------------------------------------------------------
def make_clip(page: str, sheets: str = "") -> str:
    """
    Draws a clip, and writes it to the folder of its page.

    Args:
        page: The name of the page.
        sheets: A folder to write a picture of six moments to instead.

    Returns:
        What was done.

    """
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(sys.argv[:1])
    scene = SCENES[page]
    if sheets:
        moments = [
            picture(scene=scene, time=scene.seconds * (index + 0.5) / 6)
            for index in range(6)
        ]
        pixels = np.vstack([np.hstack(moments[:3]), np.hstack(moments[3:])])
        height, width = pixels.shape[:2]
        image = QtGui.QImage(pixels.tobytes(), width, height, width * 4, QtGui.QImage.Format_ARGB32)
        image.save(os.path.join(sheets, f"{page}.png"))
        del app
        return f"{page}: drawn"

    count = round(scene.seconds * 1000 / MILLISECONDS)
    fading = round(scene.fade * 1000 / MILLISECONDS)
    first = picture(scene=scene, time=0.0)

    def frames():
        """
        Draws each picture in turn.

        Yields:
            Its pixels.

        """
        for index in range(count):
            pixels = picture(scene=scene, time=index * MILLISECONDS / 1000)
            amount = (index - (count - fading) + 1) / (fading + 1)
            if amount > 0.0 and fading:
                pixels = np.rint(pixels * (1.0 - amount) + first * amount).astype(np.uint8)
            yield pixels

    size = write_webp(
        path=os.path.join(BUILT_IN_FOLDER, page, "clip.webp"),
        frames=frames(),
        milliseconds=MILLISECONDS,
    )
    return f"{page}: {scene.seconds:g} seconds, {size / 1e6:.2f} MB"


# ----------------------------------------------------------------------------------------------------------------------
def main() -> None:
    """
    Draws the clips which were asked for.

    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pages", nargs="*", help="which to draw, or all of them")
    parser.add_argument("--sheets", default="", help="a folder to write pictures of moments to instead")
    options = parser.parse_args()
    unknown = set(options.pages) - set(SCENES)
    if unknown:
        parser.error(f"there is no clip for {', '.join(sorted(unknown))}")

    with concurrent.futures.ProcessPoolExecutor(max_workers=PROCESSES) as executor:
        jobs = [
            executor.submit(make_clip, page=page, sheets=options.sheets)
            for page in options.pages or SCENES
        ]
        for job in concurrent.futures.as_completed(jobs):
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
