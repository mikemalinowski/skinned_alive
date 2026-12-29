"""
Sends the joints of Maya to Skinned Alive while they move, along with the blendShape
weights of the meshes they are bound to, sends it meshes to open as a new scene, and brings
its skins into Maya. It needs Maya 2024 or newer.

To install it, put this file in a folder which Maya looks for plug-ins in, such as
Documents/maya/2025/plug-ins, and load it in Windows > Settings/Preferences > Plug-in
Manager. It adds a Skinned Alive menu.

To use it, press Connect in the Connection domain of Skinned Alive, then select the
skeleton here and press Connect in Skinned Alive > Live Stream.

Two more buttons in the same window only need Skinned Alive to be listening. Stream as New
Scene opens the selected meshes there, with their skeletons, in place of its scene. For a
mesh which has no skin yet, select a joint of its skeleton as well. Pull Skin puts the
weights of every skin there on the meshes here with the same names.

What is between the two BUNDLED lines is copied from dcc_plugins/shared, so change it there.
"""
import array
import contextlib
import hashlib
import json
import math
import os
import socket
import time
import uuid

from maya import cmds, mel
from maya.api import OpenMaya, OpenMayaAnim

try:
    from PySide6 import QtCore
except ImportError:
    # -- Maya 2024
    from PySide2 import QtCore

# -- BUNDLED: start
# -- These have to be the same as in the protocol.py of Skinned Alive
VERSION = 2
DEFAULT_PORT = 47700
ADDRESS = "127.0.0.1"

# -- How often to look for bones which have moved, in times a second
RATE = 120

# -- How long nothing can move before it says that it is still there, in seconds
HEARTBEAT = 1.0

# -- How long to wait for a connection, and for a message to go, in seconds. The second
# -- is short, as nothing else happens in the application while it waits.
CONNECT_TIMEOUT = 2.0
SEND_TIMEOUT = 0.1

# -- How many messages in a row can fail before it gives up
MOST_FAILURES = 3

# -- How far a number has to change to be sent. It is less than anyone could see, and
# -- more than what rounding does.
SMALLEST_CHANGE = 1e-6

# -- How long to wait for the skins, in seconds, and what the file ends with when it has
# -- them, or why there are none
PULL_TIMEOUT = 60.0
WEIGHTS_EXTENSION = ".weights"
REASON_EXTENSION = ".txt"

# -- What a scene for Skinned Alive to open ends with
SCENE_EXTENSION = ".fbx"

# -- Turns what is Z up so that Y is, as (x, y, z) to (x, z, -y)
Z_UP_TO_Y_UP = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)

IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


# ----------------------------------------------------------------------------------------------------------------------
class StreamClient:
    """
    A connection to Skinned Alive. It is asked to connect once, and does not try again by
    itself when it is lost.

        client = StreamClient()
        client.connect(port=47700, host="maya", host_version="2025", parents={"hip": None, "knee": "hip"})

        # -- Then on a timer, RATE times a second
        client.send_pose(worlds={"hip": matrix, "knee": matrix})

    The targets of blendshapes are optional. connect takes them as {"body": ["smile"]}, and
    send_pose takes their amounts as {"body": {"smile": 0.5}}.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, clock=time.monotonic):
        """
        Starts without a connection.

        Args:
            clock: Gives the time in seconds.

        """
        # -- What the user is shown
        self.status = "Not connected"

        self._clock = clock
        self._socket = None
        self._parents = {}

        # -- The bones as they were last given, and what was sent for each of them
        self._worlds = {}
        self._sent = {}
        self._last_send = 0.0

        # -- {(mesh, target): the amount which was sent}
        self._sent_amounts = {}

        # -- How many messages in a row did not go, and whether part of the last did
        self._failures = 0
        self._is_cut_off = False

    # ------------------------------------------------------------------------------------------------------------------
    def is_connected(self):
        """
        Says whether there is a connection.

        Returns:
            True if there is.

        """
        return self._socket is not None

    # ------------------------------------------------------------------------------------------------------------------
    def parents(self):
        """
        Gives the bones which it connected with.

        Returns:
            {name: name of its parent, or None}.

        """
        return self._parents

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self, port, host, host_version, parents, targets=None):
        """
        Connects, and says which bones and blendshape targets there are.

        Args:
            port: The port which Skinned Alive listens on.
            host: What this is running in, which is "maya" or "blender".
            host_version: The version of that.
            parents: {name of a bone: name of its parent, or None}, with each parent
                before its children.
            targets: {name of a mesh: [name of a target]}, or None for no blendshapes.

        Returns:
            True if it connected. If not then the status says why.

        """
        self.close()
        try:
            self._socket = socket.create_connection((ADDRESS, port), timeout=CONNECT_TIMEOUT)
        except OSError:
            self.status = f"Skinned Alive is not listening on port {port}. Press Connect in it first"
            return False

        self._socket.settimeout(SEND_TIMEOUT)
        self._parents = dict(parents)
        self._worlds = {}
        self._sent = {}
        self._sent_amounts = {}
        self._failures = 0
        self._is_cut_off = False
        self.status = f"Connected with {len(parents)} bones"
        target_count = sum(
            len(names)
            for names in (targets or {}).values()
        )
        if target_count:
            self.status += f" and {target_count} blendshape target{'' if target_count == 1 else 's'}"
        self._send(
            message={
                "type": "hello",
                "version": VERSION,
                "host": host,
                "host_version": str(host_version),
                "bones": self._parents,
                "targets": targets or {},
            },
        )

        # -- Nothing else can be understood without it
        if self._failures:
            self.close(status="Skinned Alive did not answer")
        return self.is_connected()

    # ------------------------------------------------------------------------------------------------------------------
    def close(self, status="Not connected"):
        """
        Closes the connection, if there is one.

        Args:
            status: What to show the user.

        """
        if self._socket is not None:
            held, self._socket = self._socket, None
            try:
                held.sendall((b"\n" if self._is_cut_off else b"") + b'{"type":"bye"}\n')
            except OSError:
                # -- It is closed either way, and Skinned Alive sees that too
                pass
            held.close()
        self.status = status

    # ------------------------------------------------------------------------------------------------------------------
    def send_pose(self, worlds, amounts=None):
        """
        Sends the bones which have moved relative to their parent, and the blendshape
        amounts which have changed. When nothing has it says now and then that it is still
        there.

        Args:
            worlds: {name: matrix in the world} for every bone, with Y up and in
                centimetres.
            amounts: {name of a mesh: {name of a target: amount}}, where an amount of 1 is
                all of the target, or None for no blendshapes.

        """
        if self._socket is None:
            return

        changed = {}
        for mesh_name, mesh_amounts in (amounts or {}).items():
            for target_name, amount in mesh_amounts.items():
                sent = self._sent_amounts.get((mesh_name, target_name))
                if math.isfinite(amount) and (sent is None or abs(amount - sent) > SMALLEST_CHANGE):
                    changed.setdefault(mesh_name, {})[target_name] = amount

        moved = {}
        if worlds != self._worlds:
            moved = {
                name: matrix
                for name, matrix in local_matrices(worlds=worlds, parents=self._parents).items()
                if math.isfinite(sum(matrix)) and not is_same(first=matrix, second=self._sent.get(name))
            }

        # -- What did not go is sent again the next time, as it is not kept
        message = {"type": "pose", "bones": moved}
        if changed:
            message["targets"] = changed
        if not (moved or changed) or self._send(message=message):
            self._worlds = dict(worlds)
            self._sent.update(moved)
            for mesh_name, mesh_amounts in changed.items():
                for target_name, amount in mesh_amounts.items():
                    self._sent_amounts[mesh_name, target_name] = amount

        if self._clock() - self._last_send >= HEARTBEAT:
            self._send(message={"type": "alive"})

    # ------------------------------------------------------------------------------------------------------------------
    def _send(self, message):
        """
        Sends a message. It closes the connection when that is lost, or when nothing was
        taken a few times in a row.

        Args:
            message: The message.

        Returns:
            True if all of it went.

        """
        if self._socket is None:
            return False

        # -- What went of the last one has to end, or this would be a part of it
        data = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        if self._is_cut_off:
            data = b"\n" + data

        sent = 0
        try:
            while sent < len(data):
                sent += self._socket.send(data[sent:])
        except socket.timeout:
            self._is_cut_off = self._is_cut_off or sent > 0
            self._failures += 1
            if self._failures >= MOST_FAILURES:
                self.close(status="Disconnected, as Skinned Alive stopped responding")
            return False
        except OSError:
            self.close(status="Disconnected, as Skinned Alive stopped listening")
            return False

        self._failures = 0
        self._is_cut_off = False
        self._last_send = self._clock()
        return True


# ----------------------------------------------------------------------------------------------------------------------
class SkinPull:
    """
    Asks Skinned Alive for the weights of every skin, and waits for the file they come in.
    It has a connection of its own, so nothing has to be streaming.

        pull = SkinPull()
        pull.start(port=47700, host="maya")

        # -- Then on a timer, while pull.is_waiting()
        meshes = pull.take()
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, clock=time.monotonic):
        """
        Starts without having asked.

        Args:
            clock: Gives the time in seconds.

        """
        # -- What the user is shown
        self.status = ""

        self._clock = clock
        self._path = None
        self._asked_at = 0.0

    # ------------------------------------------------------------------------------------------------------------------
    def is_waiting(self):
        """
        Says whether it has asked and has no answer yet.

        Returns:
            True if so.

        """
        return self._path is not None

    # ------------------------------------------------------------------------------------------------------------------
    def start(self, port, host):
        """
        Asks for the skins.

        Args:
            port: The port which Skinned Alive listens on.
            host: What this is running in, which is "maya" or "blender".

        Returns:
            True if it asked. If not then the status says why.

        """
        self._path = None
        request = uuid.uuid4().hex
        self.status = send_request(kind="pull_skin", request=request, port=port, host=host)
        if self.status:
            return False

        self._path = os.path.join(exchange_folder(), request)
        self._asked_at = self._clock()
        self.status = "Waiting for the skins"
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def take(self):
        """
        Looks for the answer, and removes its file. It stops waiting once there is one, or
        when it took too long, and then the status says which.

        Returns:
            What the file has for each mesh, or None when there is nothing yet or no
            weights will come.

        """
        if self._path is None:
            return None

        weights_path = f"{self._path}{WEIGHTS_EXTENSION}"
        reason_path = f"{self._path}{REASON_EXTENSION}"
        try:
            if os.path.exists(weights_path):
                self._path = None
                meshes = json.loads(_taken(path=weights_path))["meshes"]
                self.status = "The skins have arrived"
                return meshes
            if os.path.exists(reason_path):
                self._path = None
                self.status = _taken(path=reason_path)
                return None
        except (OSError, ValueError, KeyError) as error:
            self.status = f"The skins could not be read: {error}"
            return None

        if self._clock() - self._asked_at > PULL_TIMEOUT:
            self._path = None
            self.status = "Skinned Alive did not answer. It may say why in its own window"
        return None


# ----------------------------------------------------------------------------------------------------------------------
def send_request(kind, request, port, host):
    """
    Asks Skinned Alive for something, on a connection which is only for that.

    Args:
        kind: The type of the message, or None to only find out whether it listens.
        request: What the file which goes with it is called.
        port: The port which Skinned Alive listens on.
        host: What this is running in, which is "maya" or "blender".

    Returns:
        Why it could not be asked, or empty when it was.

    """
    message = {
        "type": kind,
        "version": VERSION,
        "host": host,
        "request": request,
    }
    try:
        with socket.create_connection((ADDRESS, port), timeout=CONNECT_TIMEOUT) as connection:
            if kind is not None:
                connection.sendall(json.dumps(message).encode("utf-8") + b"\n")
    except OSError:
        return f"Skinned Alive is not listening on port {port}. Press Connect in it first"
    return ""


# ----------------------------------------------------------------------------------------------------------------------
def exchange_folder():
    """
    Gives where files are left for the other end. It is the same as in the protocol.py of
    Skinned Alive.

    Returns:
        The path of the folder.

    """
    return os.path.join(
        os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share"),
        "skinned_alive",
        "exchange",
    )


# ----------------------------------------------------------------------------------------------------------------------
def _taken(path):
    """
    Reads a file, and removes it.

    Args:
        path: The path.

    Returns:
        The text.

    """
    with open(path, encoding="utf-8") as file:
        text = file.read()
    try:
        os.remove(path)
    except OSError:
        # -- Skinned Alive removes it later
        pass
    return text


# ----------------------------------------------------------------------------------------------------------------------
def local_matrices(worlds, parents):
    """
    Makes the matrix of each bone relative to its parent.

    Args:
        worlds: {name: matrix in the world}.
        parents: {name: name of its parent, or None}.

    Returns:
        {name: matrix}. One with no parent is relative to the world. One whose parent
        has a scale of zero is left out, as there is no such matrix.

    """
    inverses, result = {}, {}
    for name, world in worlds.items():
        parent = parents.get(name)
        if parent is None:
            result[name] = list(world)
            continue
        if parent not in inverses:
            inverses[parent] = inverse(matrix=worlds[parent])
        if inverses[parent] is not None:
            result[name] = multiply(first=inverses[parent], second=world)
    return result


# ----------------------------------------------------------------------------------------------------------------------
def placed(matrix, onto, scale=1.0):
    """
    Moves a matrix from the space of the application to that of Skinned Alive. Its
    position is scaled, but its axes stay the length they were, as otherwise a bone would
    scale the mesh it moves.

    Args:
        matrix: The matrix.
        onto: The space it is in, as a matrix, such as Z_UP_TO_Y_UP.
        scale: How much larger things are in the space.

    Returns:
        The matrix.

    """
    result = multiply(first=onto, second=matrix)
    for row in (0, 4, 8):
        for column in range(3):
            result[row + column] /= scale
    return result


# ----------------------------------------------------------------------------------------------------------------------
def multiply(first, second):
    """
    Multiplies two matrices.

    Args:
        first: What the second is relative to.
        second: The matrix.

    Returns:
        The matrix, as a list.

    """
    result = []
    for row in (0, 4, 8, 12):
        a, b, c, d = first[row:row + 4]
        result.extend(
            a * second[column] + b * second[column + 4] + c * second[column + 8] + d * second[column + 12]
            for column in range(4)
        )
    return result


# ----------------------------------------------------------------------------------------------------------------------
def inverse(matrix):
    """
    Inverts a matrix which only moves, turns, scales and shears.

    Args:
        matrix: The matrix.

    Returns:
        The matrix, as a list, or None if it has a scale of zero.

    """
    a, b, c, x, d, e, f, y, g, h, i, z = matrix[:12]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(determinant) < 1e-24:
        return None

    rows = (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d),
    )
    result = []
    for row in rows:
        p, q, r = (
            value / determinant
            for value in row
        )
        result.extend([p, q, r, -(p * x + q * y + r * z)])
    return result + [0.0, 0.0, 0.0, 1.0]


# ----------------------------------------------------------------------------------------------------------------------
def transposed(matrix):
    """
    Swaps the rows and the columns, as Maya has its matrices the other way round.

    Args:
        matrix: The matrix.

    Returns:
        The matrix, as a list.

    """
    return [
        matrix[column * 4 + row]
        for row in range(4)
        for column in range(4)
    ]


# ----------------------------------------------------------------------------------------------------------------------
def is_same(first, second):
    """
    Says whether two matrices are too close to tell apart.

    Args:
        first: A matrix.
        second: Another, or None.

    Returns:
        True if they are.

    """
    return second is not None and all(
        abs(a - b) <= SMALLEST_CHANGE
        for a, b in zip(first, second)
    )
# -- BUNDLED: end

WINDOW = "skinnedAliveStreamWindow"
MENU = "skinnedAliveStreamMenu"

# -- What the port is remembered as, in the preferences of Maya
PORT_OPTION = "skinnedAliveStreamPort"

# -- The command which sets weights, as Maya can only undo what a command did
WEIGHTS_COMMAND = "skinnedAliveSetWeights"

# -- How many vertices are given weights at once, so that no list has all of a large mesh
BLOCK_SIZE = 5000

# -- How far a joint can be from where it was bound and still count as being there. The first
# -- is in the units of the scene, and the second is for the axes, which are 1 long.
POSITION_TOLERANCE = 0.01
AXIS_TOLERANCE = 0.001

# -- How often to look whether the skins have arrived, in milliseconds
PULL_INTERVAL = 100

# -- What is sent as a new scene. Only what Skinned Alive can open, and the meshes as they
# -- are, since the weights which come back go by the order of the vertices.
EXPORT_SETTINGS = {
    "FBXExportSkins": "true",
    "FBXExportShapes": "true",
    "FBXExportSmoothMesh": "false",
    "FBXExportTriangulate": "false",
    "FBXExportInstances": "false",
    "FBXExportReferencedAssetsContent": "true",
    "FBXExportIncludeChildren": "false",
    "FBXExportInputConnections": "false",
    "FBXExportConstraints": "false",
    "FBXExportCameras": "false",
    "FBXExportLights": "false",
    "FBXExportBakeComplexAnimation": "false",
    "FBXExportEmbeddedTextures": "false",
    "FBXExportInAscii": "false",
    "FBXExportGenerateLog": "false",
}


# ----------------------------------------------------------------------------------------------------------------------
class MayaStream:
    """
    Sends the joints which were selected when it connected, and the blendShape weights of
    the meshes which are bound to them. It looks at where they are rather than being told
    when they change, as Maya does not say when a joint is moved by a constraint or an IK
    handle.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts without a connection.

        """
        self.client = StreamClient()

        # -- {name: (the joint, its path)}. The first says whether it still exists.
        self._joints = {}
        self._space = IDENTITY

        # -- {name of a mesh: {name of a target: (its blendShape, its weight, the envelope of
        # -- the blendShape)}}. The last two are plugs, and the first says whether they still
        # -- exist.
        self._targets = {}

        # -- What shows the status, once there is something which does
        self.on_status = None

        # -- Rather than when Maya is idle, which would keep the processor busy
        self._timer = QtCore.QTimer()
        self._timer.setInterval(1000 // RATE)
        self._timer.timeout.connect(self._on_timer)

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self, port):
        """
        Connects, and starts to send the selected joints and every joint below them.

        Args:
            port: The port which Skinned Alive listens on.

        """
        self.disconnect()
        paths = selected_joints()
        if not paths:
            self._show_status(text="Select the skeleton first")
            return

        # -- Two joints can have the same name below different parents, but only one of
        # -- them can be told apart by it
        names, self._joints = {}, {}
        for path in paths:
            name = path.rsplit("|", 1)[-1]
            if name in self._joints:
                continue
            names[path] = name
            dag_path = OpenMaya.MSelectionList().add(path).getDagPath(0)
            self._joints[name] = (OpenMaya.MObjectHandle(dag_path.node()), dag_path)

        self._targets = blendshape_plugs(joints=paths)

        # -- The API always works in centimetres, whatever the user has chosen to see
        self._space = Z_UP_TO_Y_UP if cmds.upAxis(query=True, axis=True) == "z" else IDENTITY
        is_connected = self.client.connect(
            port=port,
            host="maya",
            host_version=cmds.about(version=True),
            parents={
                name: parent_name(path=path, names=names)
                for path, name in names.items()
            },
            targets={
                mesh_name: list(plugs)
                for mesh_name, plugs in self._targets.items()
            },
        )
        if is_connected:
            self._timer.start()
        left_out = len(paths) - len(names)
        if is_connected and left_out:
            self.client.status = f"{self.client.status}, without {left_out} which have the name of another"
        self._show_status(text=self.client.status)

    # ------------------------------------------------------------------------------------------------------------------
    def disconnect(self):
        """
        Stops sending.

        """
        self._timer.stop()
        self.client.close()
        self._joints = {}
        self._targets = {}
        self._show_status(text=self.client.status)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_timer(self):
        """
        Sends the joints and weights which have changed, or stops when the joints or the
        connection have gone.

        """
        # -- Skinned Alive is busy, and what piled up would be taken for a lost connection
        if PULL.is_waiting():
            return

        if not all(
            handle.isValid() and path.isValid()
            for handle, path in self._joints.values()
        ):
            self.client.close(status="Disconnected, as the skeleton has gone")
        else:
            self.client.send_pose(
                worlds={
                    name: self._world_matrix(path=path)
                    for name, (_, path) in self._joints.items()
                },
                amounts=self._amounts(),
            )

        if not self.client.is_connected():
            self._timer.stop()
            self._joints = {}
            self._targets = {}
            self._show_status(text=self.client.status)
            OpenMaya.MGlobal.displayWarning(f"Skinned Alive: {self.client.status}")

    # ------------------------------------------------------------------------------------------------------------------
    def _amounts(self):
        """
        Gives how much of each blendShape target is used.

        Returns:
            {name of a mesh: {name of a target: amount}}, without those whose blendShape has
            been deleted.

        """
        return {
            mesh_name: {
                target_name: weight.asDouble() * envelope.asDouble()
                for target_name, (handle, weight, envelope) in plugs.items()
                if handle.isValid()
            }
            for mesh_name, plugs in self._targets.items()
        }

    # ------------------------------------------------------------------------------------------------------------------
    def _world_matrix(self, path):
        """
        Gives where a joint is, as Skinned Alive has it.

        Args:
            path: The path of the joint.

        Returns:
            The matrix.

        """
        matrix = transposed(matrix=list(path.inclusiveMatrix()))
        return matrix if self._space is IDENTITY else placed(matrix=matrix, onto=self._space)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_status(self, text):
        """
        Shows how it is going.

        Args:
            text: What to show.

        """
        self.client.status = text
        if self.on_status is not None:
            self.on_status(text)


# ----------------------------------------------------------------------------------------------------------------------
class SkippedMeshError(Exception):
    """
    Raised with why a mesh can not be given its weights.
    """


# ----------------------------------------------------------------------------------------------------------------------
class SetWeightsCommand(OpenMaya.MPxCommand):
    """
    Sets the weights of a skinCluster, so that it can be undone. Only this plugin calls it,
    with set_weights, as what it is given is too large for the arguments of a command.
    """

    # -- What the next one is given: the skinCluster, the mesh, the influences and
    # -- {vertex: weights}, with a weight for each influence
    given = None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def create():
        """
        Makes the command, for Maya.

        Returns:
            The command.

        """
        return SetWeightsCommand()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Takes what it was given.

        """
        super().__init__()
        self._given, SetWeightsCommand.given = SetWeightsCommand.given, None

        # -- For each block: its vertices, and the weights which were there
        self._before = []

    # ------------------------------------------------------------------------------------------------------------------
    def isUndoable(self):  # noqa: N802
        """
        Says that it can be undone.

        Returns:
            True.

        """
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def doIt(self, arguments):  # noqa: N802
        """
        Sets the weights.

        Args:
            arguments: What the command was called with, which is not used.

        """
        if self._given is None:
            raise RuntimeError(f"{WEIGHTS_COMMAND} is only for the Skinned Alive plug-in")
        self.redoIt()

    # ------------------------------------------------------------------------------------------------------------------
    def redoIt(self):  # noqa: N802
        """
        Sets the weights, and notes what was there.

        """
        cluster, mesh, influences, rows = self._given
        function, path, columns = _skin_function(cluster=cluster, mesh=mesh, influences=influences)
        self._before = []
        vertices = sorted(rows)
        for start in range(0, len(vertices), BLOCK_SIZE):
            block = vertices[start:start + BLOCK_SIZE]
            component = _vertex_component(vertices=block)
            self._before.append((block, function.getWeights(path, component, columns)))
            weights = OpenMaya.MDoubleArray([
                weight
                for vertex in block
                for weight in rows[vertex]
            ])
            with _normalising_off(function=function):
                function.setWeights(path, component, columns, weights, False)

    # ------------------------------------------------------------------------------------------------------------------
    def undoIt(self):  # noqa: N802
        """
        Puts back what was there.

        """
        cluster, mesh, influences, _ = self._given
        function, path, columns = _skin_function(cluster=cluster, mesh=mesh, influences=influences)
        for block, weights in self._before:
            with _normalising_off(function=function):
                function.setWeights(path, _vertex_component(vertices=block), columns, weights, False)


# ----------------------------------------------------------------------------------------------------------------------
class MayaPull:
    """
    Asks Skinned Alive for its skins, and puts them on the meshes once they arrive. Maya
    can be used while it waits.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts without having asked.

        """
        # -- What shows how it went, once there is something which does
        self.on_status = None

        self._pull = SkinPull()
        self._timer = QtCore.QTimer()
        self._timer.setInterval(PULL_INTERVAL)
        self._timer.timeout.connect(self.check)

    # ------------------------------------------------------------------------------------------------------------------
    def is_waiting(self):
        """
        Says whether it has asked and has no answer yet.

        Returns:
            True if so.

        """
        return self._pull.is_waiting()

    # ------------------------------------------------------------------------------------------------------------------
    def start(self, port):
        """
        Asks for the skins.

        Args:
            port: The port which Skinned Alive listens on.

        """
        if self.is_waiting():
            return
        if self._pull.start(port=port, host="maya"):
            self._timer.start()
            self._show_status(text=self._pull.status)
        else:
            self._show_status(text=self._pull.status, is_problem=True)

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self):
        """
        Stops waiting.

        """
        self._timer.stop()
        self._pull = SkinPull()

    # ------------------------------------------------------------------------------------------------------------------
    def check(self):
        """
        Uses the skins if they have arrived.

        """
        meshes = self._pull.take()
        if self.is_waiting():
            return

        self._timer.stop()
        if meshes is None:
            self._show_status(text=self._pull.status, is_problem=True)
            return
        text, is_problem = apply_skins(file_meshes=meshes)
        self._show_status(text=text, is_problem=is_problem)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_status(self, text, is_problem=False):
        """
        Shows how it went.

        Args:
            text: What to show.
            is_problem: Whether the user should look at it.

        """
        _tell(text=text, is_problem=is_problem)
        if self.on_status is not None:
            self.on_status(text)


# ----------------------------------------------------------------------------------------------------------------------
def _tell(text, is_problem):
    """
    Shows the user something at the bottom of Maya.

    Args:
        text: What to show.
        is_problem: Whether the user should look at it.

    """
    show = OpenMaya.MGlobal.displayWarning if is_problem else OpenMaya.MGlobal.displayInfo
    show(f"Skinned Alive: {text}")


# -- Sending meshes as a new scene
# ----------------------------------------------------------------------------------------------------------------------
def stream_as_new_scene(port):
    """
    Exports the selected meshes with their skeletons, and the whole skeleton of each
    selected joint, and has Skinned Alive open them in place of its scene.

    Args:
        port: The port which Skinned Alive listens on.

    Returns:
        What to tell the user, and whether it is a problem.

    """
    selected = cmds.ls(selection=True, objectsOnly=True, long=True) or []
    joints = [
        path
        for path in selected
        if cmds.nodeType(path) == "joint"
    ]

    # -- A joint stands for its skeleton, and not for the meshes which are below it
    others = [
        path
        for path in selected
        if path not in joints
    ]
    shapes = cmds.ls(
        others,
        dagObjects=True,
        type="mesh",
        noIntermediate=True,
        long=True,
    ) if others else []
    if not shapes and not joints:
        return "Select the meshes to send first, or a joint to send its skeleton", True

    # -- Before the export, which can take a while
    problem = send_request(kind=None, request=None, port=port, host="maya")
    if problem:
        return problem, True

    objects = objects_to_send(shapes=shapes, joints=joints)
    request = uuid.uuid4().hex
    path = os.path.join(exchange_folder(), f"{request}{SCENE_EXTENSION}")
    try:
        os.makedirs(exchange_folder(), exist_ok=True)
        _export_fbx(objects=objects, path=path)
        problem = send_request(kind="open_scene", request=request, port=port, host="maya")
    except (OSError, RuntimeError) as error:
        problem = f"The selection could not be exported: {str(error).strip()}"
    if problem:
        with contextlib.suppress(OSError):
            os.remove(path)
        return problem, True

    mesh_count = len({
        shape.rsplit("|", 1)[0]
        for shape in shapes
    })
    joint_count = len(cmds.ls(objects, type="joint") or [])
    sent = " and ".join(
        f"{count} {one if count == 1 else several}"
        for count, one, several in ((mesh_count, "mesh", "meshes"), (joint_count, "joint", "joints"))
        if count
    )
    text = f"Sent {sent} to Skinned Alive, which may ask about unsaved changes"
    repeated = _repeated_names(paths=objects)
    if repeated:
        more = f" and {len(repeated) - 3} more" if len(repeated) > 3 else ""
        text = f"{text}. Several have the name {', '.join(repeated[:3])}{more}, so Pull Skin will not find them all"
    return text, bool(repeated)


# ----------------------------------------------------------------------------------------------------------------------
def objects_to_send(shapes, joints):
    """
    Finds what goes with some meshes and joints: the influences of the skinClusters of the
    meshes, the joints below those, the whole skeleton of each joint, and everything above
    any of it.

    Args:
        shapes: The full paths of the shapes.
        joints: The full paths of the joints, which need not have anything to do with the
            meshes.

    Returns:
        The full paths of the transforms and joints, with parents before their children.

    """
    found = {
        shape.rsplit("|", 1)[0]
        for shape in shapes
    }
    for shape in shapes:
        for cluster in cmds.ls(cmds.listHistory(shape, pruneDagObjects=True) or [], type="skinCluster"):
            influences = _influences(cluster=cluster)
            found.update(influences)
            found.update(cmds.listRelatives(influences, allDescendents=True, type="joint", fullPath=True) or [])

    tops = {
        _top_joint(path=joint)
        for joint in joints
    }
    for top in tops:
        found.add(top)
        found.update(cmds.listRelatives(top, allDescendents=True, type="joint", fullPath=True) or [])

    for path in list(found):
        while path.count("|") > 1:
            path = path.rsplit("|", 1)[0]
            found.add(path)
    return sorted(found)


# ----------------------------------------------------------------------------------------------------------------------
def _top_joint(path):
    """
    Finds the highest joint of the skeleton which a joint is in, past any groups which are
    between its joints.

    Args:
        path: The full path of the joint.

    Returns:
        The full path of the highest one, which may be the joint itself.

    """
    top = path
    while path.count("|") > 1:
        path = path.rsplit("|", 1)[0]
        if cmds.nodeType(path) == "joint":
            top = path
    return top


# ----------------------------------------------------------------------------------------------------------------------
def _repeated_names(paths):
    """
    Finds the names of meshes and joints which are used more than once. Skinned Alive gives
    each an own name, so they are not the same there.

    Args:
        paths: The full paths.

    Returns:
        The names.

    """
    names = [
        path.rsplit("|", 1)[-1]
        for path in paths
        if cmds.nodeType(path) == "joint" or cmds.listRelatives(path, shapes=True, type="mesh")
    ]
    return sorted({
        name
        for name in names
        if names.count(name) > 1
    })


# ----------------------------------------------------------------------------------------------------------------------
def _export_fbx(objects, path):
    """
    Exports objects as they are, without what is below them. The selection and the settings
    of the FBX plug-in are the same afterwards. A RuntimeError is raised when it fails.

    Args:
        objects: The full paths of the objects.
        path: Where to write the file.

    """
    if not cmds.pluginInfo("fbxmaya", query=True, loaded=True):
        cmds.loadPlugin("fbxmaya", quiet=True)

    selection = cmds.ls(selection=True, long=True) or []

    # -- Selecting is not something the user did, so it should not be there to undo
    cmds.undoInfo(stateWithoutFlush=False)
    mel.eval("FBXPushSettings")
    try:
        mel.eval("FBXResetExport")
        for setting, value in EXPORT_SETTINGS.items():
            mel.eval(f"{setting} -v {value}")
        cmds.select(objects, replace=True)
        mel.eval(f'FBXExport -f "{path.replace(os.sep, "/")}" -s')
    finally:
        mel.eval("FBXPopSettings")
        cmds.select(selection, replace=True) if selection else cmds.select(clear=True)
        cmds.undoInfo(stateWithoutFlush=True)
    if not os.path.exists(path):
        raise RuntimeError("Maya did not write the file")


# -- Putting skins on meshes
# ----------------------------------------------------------------------------------------------------------------------
def apply_skins(file_meshes):
    """
    Puts weights on every mesh which has the name of one in the file, as one undo step. One
    which can not have them is left as it is, and the others still get theirs.

    Args:
        file_meshes: What the file has for each mesh.

    Returns:
        What to tell the user, and whether anything was left out.

    """
    scene_meshes = _by_name(paths=[
        cmds.listRelatives(shape, parent=True, fullPath=True)[0]
        for shape in cmds.ls(type="mesh", long=True, noIntermediate=True) or []
    ])
    joints = _by_name(paths=cmds.ls(type="joint", long=True) or [])
    selection = cmds.ls(selection=True, long=True) or []

    done, problems = 0, []
    cmds.undoInfo(openChunk=True, chunkName="Pull Skin")
    try:
        for file_mesh in file_meshes:
            name = file_mesh["name"]
            meshes = scene_meshes.get(name) or scene_meshes.get(_short_name(path=name)) or []
            if not meshes:
                problems.append(f"{name}: there is no mesh with that name")
            for mesh in meshes:
                try:
                    problems.extend(
                        f"{name}: {note}"
                        for note in _apply_skin(file_mesh=file_mesh, mesh=mesh, joints=joints)
                    )
                    done += 1
                except (SkippedMeshError, RuntimeError) as error:
                    problems.append(f"{name}: skipped, as {str(error).strip()}")

        # -- Making a skinCluster selects it
        cmds.select(selection, replace=True) if selection else cmds.select(clear=True)
    finally:
        cmds.undoInfo(closeChunk=True)

    for problem in problems:
        OpenMaya.MGlobal.displayWarning(f"Skinned Alive: {problem}")
    text = f"Pulled the skin of {done} {'mesh' if done == 1 else 'meshes'}"
    if problems:
        more = f", and {len(problems) - 1} more in the Script Editor" if len(problems) > 1 else ""
        text = f"{text}. {problems[0]}{more}"
    return text, bool(problems)


# ----------------------------------------------------------------------------------------------------------------------
def _apply_skin(file_mesh, mesh, joints):
    """
    Puts weights on a mesh. It gets a skinCluster if it has none, and one which it has gets
    the joints which are missing from it. A SkippedMeshError is raised, before anything
    changes, when the weights do not fit.

    Args:
        file_mesh: What the file has for the mesh.
        mesh: The full path of the mesh.
        joints: What _by_name gives for the joints of the scene.

    Returns:
        What the user should know about it, as a list of sentences.

    """
    shape = next(
        path
        for path in cmds.listRelatives(mesh, shapes=True, fullPath=True, type="mesh")
        if not cmds.getAttr(f"{path}.intermediateObject")
    )
    _check_topology(file_mesh=file_mesh, shape=shape)

    # -- Those which are already influences go before others with the same name
    cluster = _skin_cluster(shape=shape)
    influences = _influences(cluster=cluster) if cluster else []
    own = _by_name(paths=influences)
    found, missing = {}, []
    for column, name in enumerate(file_mesh["bones"]):
        path = _joint(name=name, mesh=mesh, joints=own) or _joint(name=name, mesh=mesh, joints=joints)
        if path is None:
            missing.append(name)
        else:
            found[column] = path
    if not found:
        raise SkippedMeshError("none of its bones are in the scene")

    wanted = list(dict.fromkeys(found.values()))
    added = [
        path
        for path in wanted
        if path not in influences
    ]
    if added:
        # -- With a skin already, all of its joints have to be there for the new ones to fit
        _check_bind_pose(joints=[*influences, *added])
    if not cluster:
        cluster = cmds.skinCluster(
            *added,
            shape,
            toSelectedBones=True,
            removeUnusedInfluence=False,
            obeyMaxInfluences=False,
            normalizeWeights=1,
        )[0]
    elif added:
        cmds.skinCluster(cluster, edit=True, addInfluence=added, weight=0.0)

    influences = _influences(cluster=cluster)
    index = {
        path: position
        for position, path in enumerate(influences)
    }
    rows = _weight_rows(
        file_weights=file_mesh["weights"],
        columns={
            column: index[path]
            for column, path in found.items()
        },
        count=len(influences),
    )
    SetWeightsCommand.given = (cluster, shape, influences, rows)
    getattr(cmds, WEIGHTS_COMMAND)()

    notes = []
    if missing:
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        notes.append(f"without {', '.join(missing[:3])}{more}, which could not be found")
    left_alone = len(file_mesh["weights"]) - len(rows)
    if left_alone:
        notes.append(f"{left_alone} vertices were left alone, as they have no weights")
    return notes


# ----------------------------------------------------------------------------------------------------------------------
def _weight_rows(file_weights, columns, count):
    """
    Makes the weights of each vertex, which add up to one.

    Args:
        file_weights: [column, weight] pairs for each vertex.
        columns: {column in the file: index of the influence}. Two can be the same
            influence, and are added up.
        count: How many influences there are.

    Returns:
        {vertex: a weight for each influence}, without those which have none.

    """
    rows = {}
    for vertex, pairs in enumerate(file_weights):
        row = [0.0] * count
        for column, weight in pairs:
            if column in columns:
                row[columns[column]] += weight
        total = math.fsum(row)
        if total > 0.0:
            rows[vertex] = [
                weight / total
                for weight in row
            ]
    return rows


# ----------------------------------------------------------------------------------------------------------------------
def _check_topology(file_mesh, shape):
    """
    Raises a SkippedMeshError unless the vertices of a mesh are in the same order as in the
    file.

    Args:
        file_mesh: What the file has for the mesh.
        shape: The full path of the shape.

    """
    function = OpenMaya.MFnMesh(OpenMaya.MSelectionList().add(shape).getDagPath(0))
    if function.numVertices != file_mesh["vertex_count"]:
        raise SkippedMeshError(
            f"it has {function.numVertices} vertices here and {file_mesh['vertex_count']} in Skinned Alive",
        )

    # -- The same as topology_fingerprint of Skinned Alive, which goes by 64 bit integers
    fingerprint = hashlib.sha256()
    for numbers in ([function.numVertices], *function.getVertices()):
        fingerprint.update(array.array("q", numbers).tobytes())
    if fingerprint.hexdigest() != file_mesh["topology"]:
        raise SkippedMeshError("its vertices or faces are in another order than in Skinned Alive")


# ----------------------------------------------------------------------------------------------------------------------
def _check_bind_pose(joints):
    """
    Raises a SkippedMeshError if joints are not where a skin has them bound, as they are
    about to be bound to another mesh where they are now. Those which no skin uses have
    nothing to be compared with.

    The skinClusters are asked and not the bindPose nodes, since those are often out of
    date, such as after an FBX is imported or a skeleton is changed.

    Args:
        joints: The full paths of the joints.

    """
    for joint in joints:
        now = OpenMaya.MMatrix(cmds.getAttr(f"{joint}.worldMatrix[0]"))
        for plug in cmds.listConnections(
            f"{joint}.worldMatrix[0]",
            source=False,
            destination=True,
            plugs=True,
            type="skinCluster",
        ) or []:
            cluster, _, attribute = plug.partition(".")
            if not attribute.startswith("matrix["):
                continue
            bound = OpenMaya.MMatrix(cmds.getAttr(f"{cluster}.bindPreMatrix{attribute[len('matrix'):]}")).inverse()
            if not _is_same_place(first=now, second=bound):
                raise SkippedMeshError(
                    f"{_short_name(path=joint)} is not where {cluster} has it bound. Go to the bind pose, and stop "
                    "whatever moves the skeleton, before pulling again",
                )


# ----------------------------------------------------------------------------------------------------------------------
def _is_same_place(first, second):
    """
    Says whether two world matrices are the same, as far as anyone could see.

    Args:
        first: The first MMatrix.
        second: The second MMatrix.

    Returns:
        True if they are.

    """
    return all(
        abs(first[index] - second[index]) <= (POSITION_TOLERANCE if index >= 12 else AXIS_TOLERANCE)
        for index in range(16)
    )


# ----------------------------------------------------------------------------------------------------------------------
def _skin_cluster(shape):
    """
    Finds the skinCluster which deforms a mesh.

    Args:
        shape: The full path of the shape.

    Returns:
        Its name, or None.

    """
    for cluster in cmds.ls(cmds.listHistory(shape, pruneDagObjects=True) or [], type="skinCluster"):
        # -- The history also has those of what the mesh is made from, such as a blend shape
        if shape in cmds.ls(cmds.skinCluster(cluster, query=True, geometry=True) or [], long=True):
            return cluster
    return None


# ----------------------------------------------------------------------------------------------------------------------
def _influences(cluster):
    """
    Gives the influences of a skinCluster.

    Args:
        cluster: Its name.

    Returns:
        Their full paths, in the order which its weights have.

    """
    node = OpenMaya.MSelectionList().add(cluster).getDependNode(0)
    return [
        path.fullPathName()
        for path in OpenMayaAnim.MFnSkinCluster(node).influenceObjects()
    ]


# ----------------------------------------------------------------------------------------------------------------------
def _skin_function(cluster, mesh, influences):
    """
    Finds what sets the weights of a skinCluster. It is found each time, as undoing and
    redoing can make another one with the same name.

    Args:
        cluster: Its name.
        mesh: The full path of the shape.
        influences: The full paths of the influences.

    Returns:
        The MFnSkinCluster, the MDagPath of the shape, and where each influence is.

    """
    selection = OpenMaya.MSelectionList().add(cluster).add(mesh)
    order = {
        path: position
        for position, path in enumerate(_influences(cluster=cluster))
    }
    columns = OpenMaya.MIntArray([
        order[path]
        for path in influences
    ])
    return OpenMayaAnim.MFnSkinCluster(selection.getDependNode(0)), selection.getDagPath(1), columns


# ----------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _normalising_off(function):
    """
    Keeps Maya from normalising the weights which are set inside it. They already add up to
    one, but it warns when that is not exact to the last digit.

    Args:
        function: The MFnSkinCluster.

    """
    plug = function.findPlug("normalizeWeights", False)
    before = plug.asShort()
    can_change = plug.isFreeToChange() == OpenMaya.MPlug.kFreeToChange
    if can_change:
        plug.setShort(0)
    try:
        yield
    finally:
        if can_change:
            plug.setShort(before)


# ----------------------------------------------------------------------------------------------------------------------
def _vertex_component(vertices):
    """
    Makes what Maya knows some vertices by.

    Args:
        vertices: The vertex ids.

    Returns:
        The component.

    """
    function = OpenMaya.MFnSingleIndexedComponent()
    component = function.create(OpenMaya.MFn.kMeshVertComponent)
    function.addElements(vertices)
    return component


# -- Blendshapes
# ----------------------------------------------------------------------------------------------------------------------
def blendshape_plugs(joints):
    """
    Finds the blendShape weights of the meshes which are bound to some joints.

    Args:
        joints: The full paths of the joints.

    Returns:
        {name of a mesh: {name of a target: (the MObjectHandle of its blendShape, the MPlug of
        its weight, the MPlug of the envelope)}}. Of two with the same name only one is there,
        as they could not be told apart.

    """
    shapes = {}
    for cluster in dict.fromkeys(cmds.listConnections(joints, type="skinCluster") or []):
        for shape in cmds.ls(cmds.skinCluster(cluster, query=True, geometry=True) or [], long=True, type="mesh"):
            shapes[shape] = None

    result = {}
    for shape in shapes:
        # -- An FBX has the name of the transform, and not that of the shape
        mesh_name = shape.rsplit("|", 2)[-2]
        if mesh_name in result:
            continue

        plugs = {}
        for blendshape in cmds.ls(cmds.listHistory(shape, pruneDagObjects=True) or [], type="blendShape"):
            # -- The history of a target mesh is there too, whose blendShapes are not for this
            if shape not in cmds.ls(cmds.blendShape(blendshape, query=True, geometry=True) or [], long=True):
                continue
            for target_name, attribute in _weight_aliases(blendshape=blendshape):
                weight, envelope = (
                    OpenMaya.MSelectionList().add(f"{blendshape}.{name}").getPlug(0)
                    for name in (attribute, "envelope")
                )
                plugs.setdefault(target_name, (OpenMaya.MObjectHandle(weight.node()), weight, envelope))
        if plugs:
            result[mesh_name] = plugs
    return result


# ----------------------------------------------------------------------------------------------------------------------
def _weight_aliases(blendshape):
    """
    Gives the targets of a blendShape.

    Args:
        blendshape: Its name.

    Returns:
        A list of (name of a target, its attribute, such as "weight[0]").

    """
    # -- Maya gives each name with its attribute after it, all in one list
    aliases = cmds.aliasAttr(blendshape, query=True) or []
    return [
        (target_name, attribute)
        for target_name, attribute in zip(aliases[::2], aliases[1::2])
        if attribute.startswith("weight[")
    ]


# -- Names
# ----------------------------------------------------------------------------------------------------------------------
def _short_name(path):
    """
    Takes the groups and the namespace off a path.

    Args:
        path: The path, such as "|rig|hero:spine".

    Returns:
        The name, such as "spine".

    """
    return path.rsplit("|", 1)[-1].rsplit(":", 1)[-1]


# ----------------------------------------------------------------------------------------------------------------------
def _by_name(paths):
    """
    Sorts paths by what they can be found with.

    Args:
        paths: The full paths.

    Returns:
        {name: the paths which have it}, both with and without the namespace.

    """
    result = {}
    for path in dict.fromkeys(paths):
        for name in {path.rsplit("|", 1)[-1], _short_name(path=path)}:
            result.setdefault(name, []).append(path)
    return result


# ----------------------------------------------------------------------------------------------------------------------
def _joint(name, mesh, joints):
    """
    Finds the joint of a bone. With several of the name, only one in the namespace of the
    mesh can be told to be the right one.

    Args:
        name: The name of the bone.
        mesh: The full path of the mesh.
        joints: What _by_name gives for the joints.

    Returns:
        The full path of the joint, or None if there is none, or no telling which.

    """
    found = joints.get(name) or joints.get(_short_name(path=name)) or []
    if len(found) > 1:
        namespace = mesh.rsplit("|", 1)[-1].rpartition(":")[0]
        found = [
            path
            for path in found
            if path.rsplit("|", 1)[-1].rpartition(":")[0] == namespace
        ]
    return found[0] if len(found) == 1 else None


# ----------------------------------------------------------------------------------------------------------------------
def selected_joints():
    """
    Finds the joints which are selected, or below what is.

    Returns:
        The full path of each, with every parent before its children.

    """
    paths = set()
    for node in cmds.ls(selection=True, long=True, type="transform") or []:
        paths.update(cmds.ls(node, long=True, type="joint") or [])
        paths.update(cmds.listRelatives(node, allDescendents=True, fullPath=True, type="joint") or [])
    return sorted(paths, key=lambda path: (path.count("|"), path))


# ----------------------------------------------------------------------------------------------------------------------
def parent_name(path, names):
    """
    Finds the closest joint above another which is sent as well.

    Args:
        path: The full path of the joint.
        names: {full path: name} of every joint which is sent.

    Returns:
        Its name, or None if there is none.

    """
    while "|" in path:
        path = path.rsplit("|", 1)[0]
        if path in names:
            return names[path]
    return None


# -- The window
STREAM = MayaStream()
PULL = MayaPull()


# ----------------------------------------------------------------------------------------------------------------------
def show_window(*args):
    """
    Opens the window, or brings it to the front.

    Args:
        *args: Whatever the menu passes, which is not used.

    """
    if cmds.window(WINDOW, exists=True):
        cmds.showWindow(WINDOW)
        return

    cmds.window(WINDOW, title="Skinned Alive Live Stream", widthHeight=(340, 200))
    cmds.columnLayout(adjustableColumn=True, rowSpacing=6, columnAttach=("both", 8))
    port = cmds.intFieldGrp(
        label="Port",
        value1=cmds.optionVar(query=PORT_OPTION) or DEFAULT_PORT,
        columnWidth2=(60, 80),
        annotation="The port which Skinned Alive listens on",
    )

    def chosen_port():
        """
        Gives the port which is in the field, and remembers it.

        Returns:
            The port.

        """
        value = cmds.intFieldGrp(port, query=True, value1=True)
        cmds.optionVar(intValue=(PORT_OPTION, value))
        return value

    cmds.button(
        label="Connect",
        annotation="Send the selected skeleton to Skinned Alive",
        command=lambda *args: STREAM.connect(port=chosen_port()),
    )
    cmds.button(
        label="Disconnect",
        command=lambda *args: STREAM.disconnect(),
    )
    cmds.separator(style="in")
    cmds.button(
        label="Stream as New Scene",
        annotation="Open the selected meshes and skeletons in Skinned Alive, in place of its scene",
        command=lambda *args: on_new_scene(),
    )
    cmds.button(
        label="Pull Skin",
        annotation="Put the weights of every skin in Skinned Alive on the meshes with the same names",
        command=lambda *args: PULL.start(port=chosen_port()),
    )
    status = cmds.text(label=STREAM.client.status, align="left", wordWrap=True)

    def on_status(text):
        """
        Shows the status, if the window is still open.

        Args:
            text: What to show.

        """
        if cmds.text(status, exists=True):
            cmds.text(status, edit=True, label=text)

    def on_new_scene():
        """
        Sends what is selected, and shows how it went.

        """
        text, is_problem = stream_as_new_scene(port=chosen_port())
        _tell(text=text, is_problem=is_problem)
        on_status(text=text)

    STREAM.on_status = on_status
    PULL.on_status = on_status
    cmds.showWindow(WINDOW)


# -- The plug-in
# ----------------------------------------------------------------------------------------------------------------------
def maya_useNewAPI():  # noqa: N802
    """
    Tells Maya that this uses version 2 of its API, by being here.

    """


# ----------------------------------------------------------------------------------------------------------------------
def initializePlugin(plugin):  # noqa: N802
    """
    Adds the menu, when Maya loads this.

    Args:
        plugin: What Maya knows the plug-in by.

    """
    OpenMaya.MFnPlugin(plugin, "Skinned Alive", "1.4").registerCommand(WEIGHTS_COMMAND, SetWeightsCommand.create)
    if cmds.about(batch=True):
        return

    if cmds.menu(MENU, exists=True):
        cmds.deleteUI(MENU)
    cmds.menu(
        MENU,
        label="Skinned Alive",
        parent=mel.eval("$skinnedAliveTemporary = $gMainWindow"),
    )
    cmds.menuItem(
        label="Live Stream",
        parent=MENU,
        command=show_window,
    )


# ----------------------------------------------------------------------------------------------------------------------
def uninitializePlugin(plugin):  # noqa: N802
    """
    Disconnects, and takes the menu and the window away, when Maya unloads this.

    Args:
        plugin: What Maya knows the plug-in by.

    """
    STREAM.on_status = None
    PULL.on_status = None
    STREAM.disconnect()
    PULL.stop()
    OpenMaya.MFnPlugin(plugin).deregisterCommand(WEIGHTS_COMMAND)
    if cmds.about(batch=True):
        return
    if cmds.window(WINDOW, exists=True):
        cmds.deleteUI(WINDOW)
    if cmds.menu(MENU, exists=True):
        cmds.deleteUI(MENU)
