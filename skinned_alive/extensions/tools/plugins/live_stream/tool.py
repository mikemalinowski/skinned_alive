"""
Poses the bones as they are in Maya or Blender, while they move there, and sets the amounts
of blendshape targets. It only listens: their plugins, which are in dcc_plugins, connect to
it and send them. When Maya asks
for the skins they are left in a file, see pull.py. It can also send a file to open as a
new scene.
"""
import contextlib
import os
from typing import Any

import numpy as np
import signalling
from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.lib import Matrix4
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from . import exchange, protocol, pull, server
from .amounts import StreamedAmounts, matching_amounts
from .matching import matching

PORT = "internal.live_stream.port"

# -- Those below are only for programs which the system trusts
LOWEST_PORT, HIGHEST_PORT = 1024, 65535

LAYER_NAME = "Live Stream"

# -- What the icon of the domain is drawn over with while it waits, and while something
# -- is connected
WAITING_COLOUR = "#4f9dff"
CONNECTED_COLOUR = "#5fd068"


# ----------------------------------------------------------------------------------------------------------------------
class LiveStreamTool(skinned_alive.Tool):
    """
    Listens on a port, and puts the bones which arrive on a transform layer of their own.
    That is directly above the bind transforms, so whatever is on the other layers is
    still added to it.

    The poses are not part of the history, as there can be sixty of them a second. Adding
    the layer is. The last pose stays on the layer when it stops.

    Blendshape targets which are sent have their amounts driven while it listens. When it
    stops they keep their last value, as one undo step. When the layer is removed they go
    back to what they were, as the bones do.
    """
    identifier = "live_stream"
    required_libraries = ["skinning", "weight_files"]
    label = "Live Stream"
    expose_to_domains = ["connection"]
    order = 10

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=PORT,
            label="Port",
            default_value=protocol.DEFAULT_PORT,
            ui_type="int",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts without listening.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.live_stream.toggle",
            callable_object=self.toggle,
            label="Connect, or stop listening",
        )

        # -- Emitted with nothing when it starts or stops listening, or something
        # -- connects or goes
        self.changed = signalling.Signal()

        self._server = server.StreamServer()
        self._server.changed.connect(self._on_server_changed)
        self._server.connected.connect(self._on_connected)
        self._server.pose_received.connect(self._on_pose_received)
        self._server.pull_requested.connect(self._on_pull_requested)
        self._server.scene_sent.connect(self._on_scene_sent)
        self._server.refused.connect(self._refuse)

        # -- While it listens: the stack, and the alpha of the layer, which is still the
        # -- same object after the layer was renamed
        self._stack: Any = None
        self._alpha: Any = None

        # -- {guid of a bone: the matrix it was last given}, to leave alone what is still
        self._applied: dict[str, np.ndarray] = {}

        # -- What drives the amounts of the blendshape targets
        self._amounts = StreamedAmounts()

        # -- Whether there is a pose which is not on the layer yet, and what puts it there
        self._is_pending = False
        self._timer: QtCore.QTimer | None = None

        # -- Whether the scene is being replaced by one which was sent, after which it goes
        # -- on listening
        self._is_opening = False

        application.scene_changed.connect(self._on_scene_changed)
        application.active_viewport_changed.connect(self._on_active_viewport_changed)

    # -- Listening
    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self, *args: Any) -> None:
        """
        Starts to listen, or stops.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self.is_listening():
            self.stop()
        else:
            self.start()

    # ------------------------------------------------------------------------------------------------------------------
    def start(self) -> bool:
        """
        Starts to listen, and adds the layer if there is none.

        Returns:
            True if it is listening.

        """
        if self.is_listening():
            return True

        # -- Before the scene is changed, as the port may be in use
        port = preferences.get_preference(preference_id=PORT)
        if not self._listen(port=port):
            return False

        self._add_layer()
        self.send_message(
            text=f"Listening for Maya and Blender on port {port}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """
        Stops listening. The layer keeps the last pose, and the blendshape targets keep
        their last amounts.

        """
        if not self.is_listening():
            return

        # -- What has arrived may not have been used yet
        if self._is_pending and self.layer_name() is not None:
            self._apply()
        self._amounts.keep()
        self._let_go()

    # ------------------------------------------------------------------------------------------------------------------
    def is_listening(self) -> bool:
        """
        Says whether an application can connect.

        Returns:
            True if it can.

        """
        return self._server.port() is not None

    # ------------------------------------------------------------------------------------------------------------------
    def is_connected(self) -> bool:
        """
        Says whether an application is connected, whether or not anything moves in it.

        Returns:
            True if one is.

        """
        return self._server.is_receiving()

    # ------------------------------------------------------------------------------------------------------------------
    def set_port(self, port: int) -> bool:
        """
        Changes the port, for now and for the next time. If it is listening then it goes
        on to listen on the new one, and what was connected has to connect again.

        Args:
            port: The port.

        Returns:
            True if it was changed.

        """
        if self.is_listening() and not self._listen(port=port):
            return False
        preferences.set_preference(preference_id=PORT, value=port)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def layer_name(self) -> str | None:
        """
        Gives the layer which the bones are put on.

        Returns:
            Its name, which the user can change, or None when it is not listening or the
            layer was removed.

        """
        if self._stack is None or self._stack.item() not in self.application().scene().items_with_traits(
            "transform_stack",
        ):
            return None
        return next(
            (
                name
                for name in self._stack.layers()
                if self._stack.parameter(f"layer.{name}.alpha") is self._alpha
            ),
            None,
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Stream", colour=colour, depth=1)
        container.setProperty("skinned_alive_tooltip", "live_stream")

        connect = library.ColourButton(
            label="Connect",
            colour=colour,
            icon_path=resources.icon("domain_connection"),
            tool_tip="Listen for Maya and Blender, and pose the bones as they do",
        )
        connect.clicked.connect(self.toggle)
        connect.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.live_stream.toggle",
        )
        connect.follow(is_active=self.is_listening, changed=self.changed)
        container.add_widget(connect, label="Connect")

        port = library.ColourButton(
            label="Port",
            colour=colour,
            icon_path=resources.icon("port"),
            tool_tip="Which port to listen on. It has to be the same in Maya and Blender",
            create_options=self.port_ui,
        )
        port.clicked.connect(port.show_options)
        port.setProperty("skinned_alive_tooltip", "live_stream_port")
        container.add_widget(port, label="Port")
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def port_ui(self) -> QtWidgets.QWidget:
        """
        Builds what the port is typed into.

        Returns:
            The widget.

        """
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(widget)
        field = QtWidgets.QSpinBox()
        field.setRange(LOWEST_PORT, HIGHEST_PORT)
        field.setValue(preferences.get_preference(preference_id=PORT))
        field.setAccessibleName("Port")

        # -- Only once it has been typed, and not for each digit
        field.setKeyboardTracking(False)

        def on_changed(port: int) -> None:
            """
            Uses the port, or goes back to the one before.

            Args:
                port: The port.

            """
            if not self.set_port(port=port):
                field.blockSignals(True)
                field.setValue(preferences.get_preference(preference_id=PORT))
                field.blockSignals(False)

        field.valueChanged.connect(on_changed)
        layout.addRow("Port", field)
        return widget

    # -- The layer
    # ------------------------------------------------------------------------------------------------------------------
    def _add_layer(self) -> None:
        """
        Finds the layer, or adds it above the bind transforms as one undo step. The active
        layer stays as it is, so that the user does not edit what is about to be replaced.

        """
        scene = self.application().scene()
        with skinned_alive.undo_chunk("Add live stream layer"):
            stack = next(iter(scene.items_with_traits("transform_stack")), None)
            if stack is None:
                stack = scene.add_item("transform_stack")
                stack.set_name("transform_stack")
            if LAYER_NAME not in stack.layers():
                stack.add_layer(LAYER_NAME)
                stack.set_layer_index(LAYER_NAME, 0)

        self._stack = stack.trait("transform_stack")
        self._alpha = self._stack.parameter(f"layer.{LAYER_NAME}.alpha")
        self._applied = {}

        # -- To see when the layer is removed, which an undo does as well
        self._stack.changed.connect(self._update_soon)

    # ------------------------------------------------------------------------------------------------------------------
    def _forget_layer(self) -> None:
        """
        Lets go of the layer, and of the scene which it is in. Any amounts which are still
        driven go back to what they were.

        """
        self._amounts.forget()
        if self._timer is not None:
            self._timer.stop()
        if self._stack is not None:
            self._stack.changed.disconnect(self._update_soon)
        self._stack = None
        self._alpha = None
        self._applied = {}
        self._is_pending = False

    # ------------------------------------------------------------------------------------------------------------------
    def _update_soon(self, *args: Any) -> None:
        """
        Updates the layer once Qt has nothing else to do. However much has arrived by
        then, it is only done once, so it never falls behind.

        Args:
            *args: Whatever a signal passes, which is not used.

        """
        if self._timer is None:
            self._timer = QtCore.QTimer()
            self._timer.setSingleShot(True)
            self._timer.setInterval(0)
            self._timer.timeout.connect(self._update)
        self._timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _update(self) -> None:
        """
        Puts the pose on the layer, or stops if the layer has gone.

        """
        if self.application() is None or not self.is_listening():
            return
        if self.layer_name() is not None:
            if self._is_pending:
                self._apply()
            return
        self._let_go()
        self.send_message(
            text="No longer listening, as the live stream layer was removed",
            kind=skinned_alive.MessageKind.REFUSAL,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _apply(self) -> None:
        """
        Puts the last pose which arrived on the layer, and sets the amounts which came with
        it.

        """
        self._is_pending = False
        source = self._server.source()
        if source is None:
            return

        self._amounts.apply(scene=self.application().scene(), sent=source.amounts)

        layer_name = self.layer_name()
        items = self._matching_bones(names=source.parents)
        apart = []
        with skinned_alive.undo_suspended():
            for name, item in items.items():
                if name not in source.pose:
                    continue

                # -- One with another parent here is placed in the world, after what is
                # -- above it. That is usual for a root, which can be below a group.
                parent = source.parents[name]
                if parent not in items or items[parent] is not item.parent():
                    apart.append((name, item))
                    continue
                if self._applied.get(item.guid()) is not source.pose[name]:
                    self._applied[item.guid()] = source.pose[name]
                    _set_combined(item=item, layer_name=layer_name, matrix=source.pose[name])

            for name, item in sorted(apart, key=lambda pair: _depth(item=pair[1])):
                world = _world_matrix(source=source, name=name)
                above = item.trait("transform").parent_world_matrix()
                local = _divided(above=above, matrix=world)
                if local is not None:
                    _set_combined(item=item, layer_name=layer_name, matrix=local)

    # ------------------------------------------------------------------------------------------------------------------
    def _matching_bones(self, names: Any) -> dict[str, Any]:
        """
        Finds the bones of the scene by name. A namespace, which Maya puts before a
        colon, only has to be the same when there is a bone which has it.

        Args:
            names: The names which were sent.

        Returns:
            {name which was sent: bone item}, where no item is in there twice.

        """
        bones = [
            (item.name(), item)
            for item in self.application().scene().items_with_traits("bone")
        ]
        return matching(names=names, candidates=bones)

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _listen(self, port: int) -> bool:
        """
        Listens on a port, and says so when it can not.

        Args:
            port: The port.

        Returns:
            True if it is listening on it.

        """
        problem = self._server.listen(port=port)
        if problem:
            self._refuse(text=f"Port {port} can not be used, so choose another: {problem}")
        return not problem

    # ------------------------------------------------------------------------------------------------------------------
    def _let_go(self) -> None:
        """
        Stops listening, and lets go of the scene.

        """
        self._forget_layer()
        self._server.stop()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_connected(self, source: server.Source) -> None:
        """
        Says which application has connected, and which bones and blendshape targets are not
        the same in both.

        Args:
            source: The application.

        """
        # -- What this one sends is not relative to what the last one did
        self._applied = {}

        # -- Those which the last one drove and this one does not have stay as they are
        self._amounts.keep(still_sent=source.targets)

        found = self._matching_bones(names=source.parents)
        found_targets = matching_amounts(scene=self.application().scene(), keys=source.targets)
        if not found and not found_targets:
            self._refuse(text=f"{source.label} is connected, but none of its bones are in the scene")
            return

        missing = [
            name
            for name in source.parents
            if name not in found
        ]
        not_sent = [
            item.name()
            for item in self.application().scene().items_with_traits("bone")
            if item not in found.values()
        ]
        missing_targets = [
            target_name
            for mesh_name, target_name in source.targets
            if (mesh_name, target_name) not in found_targets
        ]
        text = f"{source.label} is connected and poses {_count_text(count=len(found))}"
        if found_targets:
            text = f"{text} and {_count_text(count=len(found_targets), what='blendshape target')}"
        if missing:
            text = f"{text}. The scene does not have {_names_text(names=missing)}"
        if missing_targets:
            text = f"{text}. The scene does not have the blendshape targets {_names_text(names=missing_targets)}"
        if not_sent:
            text = f"{text}. It does not send {_names_text(names=not_sent)}"
        self.send_message(
            text=text,
            kind=(
                skinned_alive.MessageKind.PARTIAL
                if missing or missing_targets or not_sent
                else skinned_alive.MessageKind.SUCCESS
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_pose_received(self) -> None:
        """
        Asks for the pose to be put on the layer.

        """
        self._is_pending = True
        self._update_soon()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_pull_requested(self, request: str, label: str) -> None:
        """
        Leaves the weights of every skin where the application looks for them.

        Args:
            request: What the application knows the answer by.
            label: What the user knows the application as.

        """
        meshes = pull.skinned_meshes(scene=self.application().scene())
        problem = pull.answer(request=request, meshes=meshes)
        if problem:
            self._refuse(text=f"{label} asked for the skins, but {problem[0].lower()}{problem[1:]}")
            return

        several = [
            mesh.name()
            for mesh in meshes
            if len(skinned_alive.library("skinning").skins_on_mesh(mesh=mesh)) > 1
        ]
        text = f"{label} was given the weights of {len(meshes)} {'mesh' if len(meshes) == 1 else 'meshes'}"
        if several:
            text = f"{text}, but only of the first skin on {_names_text(names=several)}"
        self.send_message(
            text=text,
            kind=skinned_alive.MessageKind.PARTIAL if several else skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_sent(self, request: str, label: str) -> None:
        """
        Opens a scene which was sent, once the connection has been dealt with, as the user
        may be asked something first.

        Args:
            request: What the file is called.
            label: What the user knows the application as.

        """
        QtCore.QTimer.singleShot(0, lambda: self._open_sent_scene(request=request, label=label))

    # ------------------------------------------------------------------------------------------------------------------
    def _open_sent_scene(self, request: str, label: str) -> None:
        """
        Replaces the scene with one which was sent, and removes its file.

        Args:
            request: What the file is called.
            label: What the user knows the application as.

        """
        if self.application() is None:
            return

        path = os.path.join(protocol.exchange_folder(), f"{request}{protocol.SCENE_EXTENSION}")
        try:
            # -- Such as a dialog for saving the scene which this would replace
            if QtWidgets.QApplication.activeModalWidget() is not None:
                self._refuse(text=f"{label} sent a scene, but close the dialog which is open first")
            elif self.application().can_replace_scene():
                self._replace_scene(path=path, label=label)
            else:
                self._refuse(text=f"The scene from {label} was not opened, so that nothing unsaved is lost")
        finally:
            with contextlib.suppress(OSError):
                os.remove(path)
            with contextlib.suppress(OSError):
                exchange.remove_old_files()

    # ------------------------------------------------------------------------------------------------------------------
    def _replace_scene(self, path: str, label: str) -> None:
        """
        Opens a file in place of the scene, and says how that went.

        Args:
            path: The file.
            label: What the user knows the application as.

        """
        notes = []
        self.application().translator_messages.connect(notes.extend)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self._is_opening = True
        try:
            is_open = self.application().open(path)
        finally:
            self._is_opening = False
            QtWidgets.QApplication.restoreOverrideCursor()
            self.application().translator_messages.disconnect(notes.extend)

        if not is_open:
            self._refuse(text=". ".join([f"The scene from {label} could not be opened", *notes]))
            return

        count = len(self.application().scene().items_with_traits("mesh"))
        what = "mesh" if count == 1 else "meshes"
        if not count:
            # -- Only a skeleton was sent
            count = len(self.application().scene().items_with_traits("bone"))
            what = "bone" if count == 1 else "bones"
        text = f"Opened {count} {what} from {label} as a new scene"
        self.send_message(
            text=". ".join([text, *notes]),
            kind=skinned_alive.MessageKind.PARTIAL if notes else skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_server_changed(self) -> None:
        """
        Shows over the icon of the domain what is going on.

        """
        domain = self.domain()
        if domain is not None:
            if self.is_listening():
                domain.apply_icon_overlay(
                    label=self.identifier,
                    icon=resources.icon("overlay_connection"),
                    colour=CONNECTED_COLOUR if self.is_connected() else WAITING_COLOUR,
                    pulse=not self.is_connected(),
                )
            else:
                domain.remove_icon_overlay(label=self.identifier)
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, scene: Any) -> None:
        """
        Stops when another file is opened, as its bones may be others. One which was sent
        has those of the application, so then it goes on.

        Args:
            scene: The new scene.

        """
        if self.is_listening() and self._is_opening:
            # -- Not a step in the history, as the scene has only just been opened
            self._forget_layer()
            with skinned_alive.undo_suspended():
                self._add_layer()
        elif self.is_listening():
            self._let_go()
            self.send_message(
                text="No longer listening, as the scene was replaced",
                kind=skinned_alive.MessageKind.PARTIAL,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_active_viewport_changed(self, viewport: Any) -> None:
        """
        Stops when the last viewport is closed, so that the port is free again.

        Args:
            viewport: The viewport, or None.

        """
        if viewport is None:
            self.stop()

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why something was not done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def _set_combined(item: Any, layer_name: str, matrix: Any) -> None:
    """
    Sets a layer so that it and those below it come to a matrix.

    Args:
        item: The bone.
        layer_name: The layer.
        matrix: The matrix relative to the parent.

    """
    transform = item.trait("transform")
    names = transform.layers()
    below = transform.matrix(names[0])
    for name in names[1:names.index(layer_name)]:
        alpha = min(1.0, max(0.0, transform.get_layer_alpha(name)))
        below = below @ transform.matrix(name).faded(alpha=alpha)

    # -- With a scale of zero nothing above it can make a difference
    result = _divided(above=below, matrix=Matrix4(matrix))
    if result is not None:
        transform.set_matrix(result, layer_name)


# ----------------------------------------------------------------------------------------------------------------------
def _divided(above: Matrix4, matrix: Matrix4) -> Matrix4 | None:
    """
    Makes a matrix relative to another.

    Args:
        above: What to make it relative to.
        matrix: The matrix.

    Returns:
        The matrix, or None if the other has a scale of zero.

    """
    try:
        return above.inverse() @ matrix
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------------------------------------
def _world_matrix(source: server.Source, name: str) -> Matrix4:
    """
    Gives where a bone is in the application which sent it.

    Args:
        source: The application.
        name: The bone.

    Returns:
        The matrix. A bone above it which has not been sent yet is left out.

    """
    result = source.pose[name]
    parent = source.parents[name]
    while parent is not None:
        result = source.pose.get(parent, np.eye(4)) @ result
        parent = source.parents[parent]
    return Matrix4(result)


# ----------------------------------------------------------------------------------------------------------------------
def _depth(item: Any) -> int:
    """
    Counts what an item is below.

    Args:
        item: The item.

    Returns:
        How many items are above it.

    """
    depth = 0
    while item.parent() is not None:
        item = item.parent()
        depth += 1
    return depth


# ----------------------------------------------------------------------------------------------------------------------
def _names_text(names: list[str]) -> str:
    """
    Lists the first few of some names.

    Args:
        names: The names.

    Returns:
        Such as "a, b, c and 4 more".

    """
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return f"{', '.join(names[:3])}{more}"


# ----------------------------------------------------------------------------------------------------------------------
def _count_text(count: int, what: str = "bone") -> str:
    """
    Says how many of something there are.

    Args:
        count: How many.
        what: What one of them is called.

    Returns:
        Such as "1 bone".

    """
    return f"1 {what}" if count == 1 else f"{count} {what}s"
