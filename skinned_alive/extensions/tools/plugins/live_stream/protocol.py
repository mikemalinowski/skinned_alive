"""
The messages which Maya and Blender send, and how they are read.

Only they send. Skinned Alive listens, and never writes to the connection. A message
is JSON on a line of its own, in UTF-8, with a "type":

    hello   Always first. It has the version, the host ("maya" or "blender"), its
            host_version, the scene, and the bones as {name: name of its parent, or None}.
            A parent is always before its children. It can also have targets, which are
            those of the blendshapes as {name of a mesh: [name of a target]}.
    pose    The bones which moved, as {name: 16 numbers}. They are the matrix relative to
            the parent in the hello, or to the world without one, row by row for column
            vectors, so the position is the last column. Y is up, in centimetres. It can
            also have targets, which are the amounts which changed, as {name of a mesh:
            {name of a target: amount}}. An amount of 1 is all of the target. The bones are
            always there, but can be empty.
    alive   Sent now and then while nothing moves.
    bye     The host is about to disconnect.

These are sent on a connection of their own, without a hello, so that they do not take
over from what is streaming. They have the version, the host, and a request, which is 32
hexadecimal digits. What goes with them is a file in the exchange_folder with the name of
the request:

    pull_skin   Asks for the weights of every skin. The answer is a weights file, or a
                text file with why there is none.
    open_scene  Asks for an FBX file, which is there already, to be opened as a new scene.

What sends them is dcc_plugins/shared/stream_client.py, which goes into plugins with
no access to this file. The VERSION and DEFAULT_PORT of both have to be the same.
"""
import json
import os
import re
from typing import Any

import numpy as np

# -- What a hello has to have. Raise it when an older plugin would be misunderstood.
VERSION = 2

DEFAULT_PORT = 47700

# -- Only programs on this computer can connect
ADDRESS = "127.0.0.1"

# -- {what a hello says: what the user sees it called}
HOSTS = {
    "maya": "Maya",
    "blender": "Blender",
}

# -- How long there can be nothing at all before the host is taken to be stuck, in
# -- seconds. It sends an alive every second.
SILENCE = 5.0

# -- The longest a line can be, in bytes. A pose of 45 bones is about 6 KB.
LONGEST_LINE = 16 * 1024 * 1024

# -- The largest an amount can be, either way. It is far more than any which makes sense.
LARGEST_AMOUNT = 1e6

# -- What a request can be. It becomes a file name, so it must not be able to be a path.
REQUEST_PATTERN = re.compile(r"[0-9a-f]{32}")

# -- What the file with why there are no weights ends with
REASON_EXTENSION = ".txt"

# -- What a scene to open ends with
SCENE_EXTENSION = ".fbx"


# ----------------------------------------------------------------------------------------------------------------------
class ProtocolError(ValueError):
    """
    Raised for a line which is not a message.
    """


# ----------------------------------------------------------------------------------------------------------------------
class LineBuffer:
    """
    Puts what arrives back together into lines, as it can be split anywhere.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with nothing.

        """
        self._pending = b""

    # ------------------------------------------------------------------------------------------------------------------
    def feed(self, data: bytes) -> list[bytes]:
        """
        Takes what has arrived. Raises a ProtocolError when a line does not end.

        Args:
            data: The bytes.

        Returns:
            The lines which are now whole, without those which are empty.

        """
        *lines, self._pending = (self._pending + data).split(b"\n")
        if len(self._pending) > LONGEST_LINE:
            self._pending = b""
            raise ProtocolError("a line does not end")
        return [
            line
            for line in lines
            if line.strip()
        ]


# ----------------------------------------------------------------------------------------------------------------------
def decode(line: bytes) -> dict[str, Any]:
    """
    Reads a message. All of it is checked, as anything on this computer can connect.
    Raises a ProtocolError if there is anything wrong with it.

    Args:
        line: The line.

    Returns:
        The message, where the bones of a pose are 4x4 arrays. A hello and a pose always
        have targets, which may be empty.

    """
    try:
        message = json.loads(line)
    except (ValueError, RecursionError) as error:
        raise ProtocolError(f"it is not JSON: {error}") from error

    if not isinstance(message, dict):
        raise ProtocolError("it is not an object")

    kind = message.get("type")
    if kind == "hello":
        _check_hello(message=message)
    elif kind == "pose":
        message["bones"] = _pose_matrices(bones=message.get("bones"))
        message["targets"] = _pose_amounts(targets=message.get("targets", {}))
    elif kind in ("pull_skin", "open_scene"):
        _check_sender(message=message)
        if not isinstance(message.get("request"), str) or not REQUEST_PATTERN.fullmatch(message["request"]):
            raise ProtocolError(f"its {kind} has no request")
    elif kind not in ("alive", "bye"):
        raise ProtocolError(f"there is no type {kind!r}")
    return message


# ----------------------------------------------------------------------------------------------------------------------
def exchange_folder() -> str:
    """
    Gives where files are left for the other application.

    Returns:
        The path of the folder, which may not exist.

    """
    return os.path.join(
        os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share"),
        "skinned_alive",
        "exchange",
    )


# ----------------------------------------------------------------------------------------------------------------------
def _check_sender(message: dict[str, Any]) -> None:
    """
    Checks the version and the host of a message.

    Args:
        message: The message.

    """
    if message.get("version") != VERSION:
        raise ProtocolError(
            f"its plugin has version {message.get('version')} and this needs {VERSION}, so install the plugin "
            f"which came with Skinned Alive",
        )

    if not isinstance(message.get("host"), str) or message["host"] not in HOSTS:
        raise ProtocolError(f"there is no host {message.get('host')!r}")


# ----------------------------------------------------------------------------------------------------------------------
def _check_hello(message: dict[str, Any]) -> None:
    """
    Checks the first message.

    Args:
        message: The message.

    """
    _check_sender(message=message)
    bones = message.get("bones")
    if not isinstance(bones, dict):
        raise ProtocolError("a hello has no bones")

    # -- With each parent first there can be no loop, so it is safe to go up them
    seen = {None}
    for name, parent in bones.items():
        if not isinstance(parent, (str, type(None))) or parent not in seen:
            raise ProtocolError(f"the parent of {name} is not before it")
        seen.add(name)

    # -- A plugin from before there were blendshapes does not have these
    targets = message.setdefault("targets", {})
    if not isinstance(targets, dict):
        raise ProtocolError("the targets of a hello are not an object")
    for mesh_name, target_names in targets.items():
        are_names = isinstance(target_names, list) and all(
            isinstance(target_name, str)
            for target_name in target_names
        )
        if not are_names:
            raise ProtocolError(f"the targets of {mesh_name} are not names")


# ----------------------------------------------------------------------------------------------------------------------
def _pose_amounts(targets: Any) -> dict[str, dict[str, float]]:
    """
    Reads the amounts of a pose.

    Args:
        targets: What the message has.

    Returns:
        {name of a mesh: {name of a target: amount}}.

    """
    if not isinstance(targets, dict):
        raise ProtocolError("the targets of a pose are not an object")

    amounts = {}
    for mesh_name, sent in targets.items():
        if not isinstance(sent, dict):
            raise ProtocolError(f"the targets of {mesh_name} are not an object")
        amounts[mesh_name] = {}
        for target_name, amount in sent.items():
            # -- A bool counts as an int, and an int can be too large for a float
            is_number = isinstance(amount, (int, float)) and not isinstance(amount, bool)
            if not is_number or not abs(amount) <= LARGEST_AMOUNT:
                raise ProtocolError(f"{target_name} of {mesh_name} does not have an amount")
            amounts[mesh_name][target_name] = float(amount)
    return amounts


# ----------------------------------------------------------------------------------------------------------------------
def _pose_matrices(bones: Any) -> dict[str, np.ndarray]:
    """
    Reads the bones of a pose.

    Args:
        bones: What the message has.

    Returns:
        {name: 4x4 matrix}.

    """
    if not isinstance(bones, dict):
        raise ProtocolError("a pose has no bones")

    matrices = {}
    for name, values in bones.items():
        try:
            matrix = np.array(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ProtocolError(f"{name} has something which is not a number") from error

        # -- One which is not finite would spread to every bone below it
        if matrix.shape != (16,) or not np.isfinite(matrix).all():
            raise ProtocolError(f"{name} does not have 16 numbers")
        matrices[name] = matrix.reshape(4, 4)
    return matrices
