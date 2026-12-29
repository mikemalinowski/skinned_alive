"""
Sends the bones of a Blender armature to Skinned Alive while they move, along with the shape
keys of the meshes it deforms. It needs Blender 3.6 or newer.

To install it, choose this file in Edit > Preferences > Add-ons > Install from Disk, and
turn Skinned Alive Live Stream on.

To use it, press Connect in the Connection domain of Skinned Alive, then select the
armature here and press Connect in the Skinned Alive tab at the side of the 3D view, which
the N key shows.

What is between the two BUNDLED lines is copied from dcc_plugins/shared, so change it there.
"""
import json
import math
import os
import socket
import time
import uuid

import bpy

bl_info = {
    "name": "Skinned Alive Live Stream",
    "author": "Skinned Alive",
    "version": (1, 1, 0),
    "blender": (3, 6, 0),
    "location": "3D View > Sidebar > Skinned Alive",
    "description": "Sends the bones and shape keys of a character to Skinned Alive while they move",
    "category": "Animation",
}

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

# -- {what the user can choose: how many centimetres one unit of Blender is}
UNITS = {
    "m": 100.0,
    "cm": 1.0,
    "mm": 0.1,
}


# ----------------------------------------------------------------------------------------------------------------------
class BlenderStream:
    """
    Sends the armature which was selected when it connected, and the shape keys of the
    meshes which it deforms. It looks at where the bones
    are rather than being told when they change, so that nothing has to be added to the
    handlers of Blender.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts without a connection.

        """
        self.client = StreamClient()

        # -- By name, as an undo in Blender replaces the object itself
        self._armature_name = ""
        self._centimetres = 100.0

        # -- {name of a mesh: [name of a shape key]}, by name as well
        self._targets = {}

        # -- Blender knows a timer by the object it was given, and Python makes a new one
        # -- each time a method is asked for
        self._timer = self._on_timer

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self, armature, port, centimetres):
        """
        Connects, and starts to send the bones of an armature.

        Args:
            armature: The armature object.
            port: The port which Skinned Alive listens on.
            centimetres: How many centimetres one unit of Blender is.

        Returns:
            True if it connected. If not then the status of the client says why.

        """
        self.disconnect()
        self._armature_name = armature.name
        self._centimetres = centimetres
        self._targets = shape_key_names(armature=armature)
        is_connected = self.client.connect(
            port=port,
            host="blender",
            host_version=bpy.app.version_string,
            parents=bone_parents(armature=armature),
            targets=self._targets,
        )

        # -- Persistent, or opening another file would stop it without a word
        if is_connected:
            bpy.app.timers.register(self._timer, persistent=True)
        return is_connected

    # ------------------------------------------------------------------------------------------------------------------
    def disconnect(self):
        """
        Stops sending.

        """
        if bpy.app.timers.is_registered(self._timer):
            bpy.app.timers.unregister(self._timer)
        self.client.close()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_timer(self):
        """
        Sends the bones and shape keys which have changed, or stops when the bones or the
        connection have gone.

        Returns:
            How long until the next time, in seconds, or None for never.

        """
        armature = bpy.data.objects.get(self._armature_name)
        worlds = self._world_matrices(armature=armature) if armature is not None and armature.pose else None
        if worlds is None:
            self.client.close(status="Disconnected, as the armature has gone")
        else:
            self.client.send_pose(worlds=worlds, amounts=self._amounts())

        if self.client.is_connected():
            return 1.0 / RATE
        redraw_panels()
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def _amounts(self):
        """
        Gives how much of each shape key is used.

        Returns:
            {name of a mesh: {name of a shape key: amount}}, without those which have gone.

        """
        amounts = {}
        for mesh_name, names in self._targets.items():
            keys = shape_keys(item=bpy.data.objects.get(mesh_name))
            amounts[mesh_name] = {
                name: 0.0 if keys[name].mute else keys[name].value
                for name in names
                if name in keys
            }
        return amounts

    # ------------------------------------------------------------------------------------------------------------------
    def _world_matrices(self, armature):
        """
        Gives where each bone is, as Skinned Alive has it.

        An FBX file which was imported has its axes and its unit on the armature, as a
        quarter turn and a scale of 0.01. So the matrix of the armature is a part of the
        space the bones are in, and is not one of them.

        Args:
            armature: The armature object.

        Returns:
            {name: matrix}, or None if the bones are not those which it connected with.

        """
        space = multiply(first=Z_UP_TO_Y_UP, second=flat(matrix=armature.matrix_world))
        space = [
            value * self._centimetres if index < 12 else value
            for index, value in enumerate(space)
        ]
        scale = abs(armature.matrix_world.to_3x3().determinant()) ** (1.0 / 3.0) * self._centimetres
        if not scale or bone_parents(armature=armature) != self.client.parents():
            return None
        return {
            bone.name: placed(matrix=flat(matrix=bone.matrix), onto=space, scale=scale)
            for bone in armature.pose.bones
        }


# ----------------------------------------------------------------------------------------------------------------------
def flat(matrix):
    """
    Turns a matrix of Blender into 16 numbers.

    Args:
        matrix: The matrix.

    Returns:
        The numbers, row by row.

    """
    return [
        value
        for row in matrix
        for value in row
    ]


# ----------------------------------------------------------------------------------------------------------------------
def bone_parents(armature):
    """
    Lists the bones of an armature.

    Args:
        armature: The armature object.

    Returns:
        {name: name of its parent, or None}, with each parent before its children.

    """
    parents = {}

    def add(bones):
        """
        Adds some bones, and those below them.

        Args:
            bones: The bones.

        """
        for bone in bones:
            parents[bone.name] = bone.parent.name if bone.parent else None
            add(bones=bone.children)

    add(
        bones=[
            bone
            for bone in armature.pose.bones
            if bone.parent is None
        ],
    )
    return parents


# ----------------------------------------------------------------------------------------------------------------------
def shape_keys(item):
    """
    Finds the shape keys of a mesh which have an amount.

    Args:
        item: The object, or None.

    Returns:
        {name: shape key}, without the basis, which is the rest shape. It is empty when the
        keys are absolute, as those are one after the other in time and have no amounts.

    """
    keys = item.data.shape_keys if item is not None and item.type == "MESH" else None
    if keys is None or not keys.use_relative:
        return {}
    return {
        key.name: key
        for key in keys.key_blocks
        if key != keys.reference_key
    }


# ----------------------------------------------------------------------------------------------------------------------
def shape_key_names(armature):
    """
    Lists the shape keys of every mesh which an armature deforms.

    Args:
        armature: The armature object.

    Returns:
        {name of a mesh: [name of a shape key]}, without the meshes which have none.

    """
    names = {
        item.name: list(shape_keys(item=item))
        for item in bpy.data.objects.values()
        if item.type == "MESH" and item.find_armature() == armature
    }
    return {
        mesh_name: key_names
        for mesh_name, key_names in names.items()
        if key_names
    }


# ----------------------------------------------------------------------------------------------------------------------
def redraw_panels():
    """
    Draws the panels again, as Blender does not see that the status has changed.

    """
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


STREAM = BlenderStream()


# -- What is shown
# ----------------------------------------------------------------------------------------------------------------------
class SkinnedAliveStreamSettings(bpy.types.PropertyGroup):
    """
    The settings, which are saved with the scene.
    """
    port: bpy.props.IntProperty(
        name="Port",
        description="The port which Skinned Alive listens on",
        default=DEFAULT_PORT,
        min=1024,
        max=65535,
    )
    unit: bpy.props.EnumProperty(
        name="Blender Unit",
        description="How large one unit of Blender is",
        items=[
            ("m", "Metre", "What Blender starts with"),
            ("cm", "Centimetre", ""),
            ("mm", "Millimetre", ""),
        ],
        default="m",
    )


# ----------------------------------------------------------------------------------------------------------------------
class SKINNED_ALIVE_OT_connect(bpy.types.Operator):  # noqa: N801
    """
    Connects.
    """
    bl_idname = "skinned_alive.connect"
    bl_label = "Connect"
    bl_description = "Send the selected armature to Skinned Alive"

    # ------------------------------------------------------------------------------------------------------------------
    def execute(self, context):
        """
        Runs it.

        Args:
            context: The context of Blender.

        Returns:
            Whether it worked, as Blender has it.

        """
        # -- A mesh stands for the armature which moves it
        selected = context.object
        armature = selected.find_armature() if selected and selected.type == "MESH" else selected
        if armature is None or armature.type != "ARMATURE":
            self.report({"WARNING"}, "Select the armature first")
            return {"CANCELLED"}

        settings = context.scene.skinned_alive_stream
        is_connected = STREAM.connect(
            armature=armature,
            port=settings.port,
            centimetres=UNITS[settings.unit],
        )
        if not is_connected:
            self.report({"WARNING"}, STREAM.client.status)
            return {"CANCELLED"}
        return {"FINISHED"}


# ----------------------------------------------------------------------------------------------------------------------
class SKINNED_ALIVE_OT_disconnect(bpy.types.Operator):  # noqa: N801
    """
    Disconnects.
    """
    bl_idname = "skinned_alive.disconnect"
    bl_label = "Disconnect"
    bl_description = "Stop sending"

    # ------------------------------------------------------------------------------------------------------------------
    def execute(self, context):
        """
        Runs it.

        Args:
            context: The context of Blender, which is not used.

        Returns:
            That it worked, as Blender has it.

        """
        STREAM.disconnect()
        return {"FINISHED"}


# ----------------------------------------------------------------------------------------------------------------------
class SKINNED_ALIVE_PT_stream(bpy.types.Panel):  # noqa: N801
    """
    The panel at the side of the 3D view.
    """
    bl_label = "Live Stream"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Skinned Alive"

    # ------------------------------------------------------------------------------------------------------------------
    def draw(self, context):
        """
        Lays out the panel.

        Args:
            context: The context of Blender.

        """
        settings = context.scene.skinned_alive_stream
        is_connected = STREAM.client.is_connected()
        column = self.layout.column()
        column.enabled = not is_connected
        column.prop(settings, "port")
        column.prop(settings, "unit")
        operator = SKINNED_ALIVE_OT_disconnect if is_connected else SKINNED_ALIVE_OT_connect
        self.layout.operator(operator.bl_idname)
        self.layout.label(text=STREAM.client.status)


CLASSES = (
    SkinnedAliveStreamSettings,
    SKINNED_ALIVE_OT_connect,
    SKINNED_ALIVE_OT_disconnect,
    SKINNED_ALIVE_PT_stream,
)


# -- The add-on
# ----------------------------------------------------------------------------------------------------------------------
def register():
    """
    Adds everything, when Blender turns this on.

    """
    for item in CLASSES:
        bpy.utils.register_class(item)
    bpy.types.Scene.skinned_alive_stream = bpy.props.PointerProperty(type=SkinnedAliveStreamSettings)


# ----------------------------------------------------------------------------------------------------------------------
def unregister():
    """
    Disconnects and takes everything away, when Blender turns this off.

    """
    STREAM.disconnect()
    del bpy.types.Scene.skinned_alive_stream
    for item in reversed(CLASSES):
        bpy.utils.unregister_class(item)
