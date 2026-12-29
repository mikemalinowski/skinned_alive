"""
What the plugins for Maya and Blender have in common: connecting to Skinned Alive, and
sending it the bones which have moved and the blendshape amounts which have changed,
asking it for its skins, and sending it a scene to open. It never reads from the
connection, as the skins come in a file.

A plugin has to be a single file to be easy to install, so everything below the imports
is copied into each of them. Run this after changing it:

    .\\venv\\Scripts\\python.exe scripts\\build_dcc_plugins.py

It only uses what every Python has, as that of Maya may not have numpy. The messages are
described in skinned_alive/extensions/tools/plugins/live_stream/protocol.py.

A matrix is 16 numbers, row by row for column vectors, so the position is the last column.
"""
import json
import math
import os
import socket
import time
import uuid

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
