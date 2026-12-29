"""
Listens for Maya and Blender, and keeps the last pose which was sent. It knows nothing
about the scene, see tool.py for that.
"""
import dataclasses
import logging
import time
from typing import Any

import numpy as np
import signalling
from Qt import QtCore, QtNetwork

from . import protocol

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Source:
    """
    An application which is connected, once it has said hello.
    """

    # -- What the user knows it as, such as "Maya"
    label: str

    # -- {name: name of its parent, or None}, with each parent before its children
    parents: dict[str, str | None]

    # -- {name: the last matrix which arrived, relative to the parent}. An array is
    # -- never changed, so one which is the same object has not moved.
    pose: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)

    # -- The blendshape targets it said it has, as (mesh, target)
    targets: list[tuple[str, str]] = dataclasses.field(default_factory=list)

    # -- {(mesh, target): the last amount which arrived}
    amounts: dict[tuple[str, str], float] = dataclasses.field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------------
class StreamServer:
    """
    Listens on a port of this computer. It runs in the event loop of Qt, so nothing
    arrives while something else is going on. Nothing is ever sent back.

    There is one source at a time. When another application says hello it takes over, as
    that is where the user last pressed connect.
    """

    # -- How often to look whether the source has gone quiet, in milliseconds
    CHECK_INTERVAL = 500

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts without listening.

        """
        # -- Emitted with nothing when it starts or stops listening, or the source
        # -- comes, goes, goes quiet or is heard again
        self.changed = signalling.Signal()

        # -- Emitted with the Source once it has said hello
        self.connected = signalling.Signal()

        # -- Emitted with nothing when bones have moved, or amounts have changed
        self.pose_received = signalling.Signal()

        # -- Emitted with the request and what the user knows the application as, when it
        # -- asks for the skins
        self.pull_requested = signalling.Signal()

        # -- Emitted with the same, when it has left a scene to open
        self.scene_sent = signalling.Signal()

        # -- Emitted with why, as a sentence, when an application was turned away
        self.refused = signalling.Signal()

        self._server: QtNetwork.QTcpServer | None = None
        self._check_timer: QtCore.QTimer | None = None

        # -- {socket: what it has sent of the next line}
        self._sockets: dict[Any, protocol.LineBuffer] = {}

        self._source: Source | None = None
        self._source_socket: Any = None
        self._last_heard = 0.0
        self._is_quiet = False

    # ------------------------------------------------------------------------------------------------------------------
    def listen(self, port: int) -> str:
        """
        Starts to listen, in place of any port it was listening on.

        Args:
            port: The port, or 0 for any which is free.

        Returns:
            Why it could not, or empty when it is listening. It then still listens on the
            port it did before.

        """
        # -- Its own port would be in use by itself
        if self._server is not None and self._server.serverPort() == port:
            return ""

        server = QtNetwork.QTcpServer()
        if not server.listen(QtNetwork.QHostAddress(protocol.ADDRESS), port):
            return server.errorString()

        self._close()
        self._server = server
        server.newConnection.connect(self._on_new_connection)
        self._check_timer = QtCore.QTimer()
        self._check_timer.setInterval(self.CHECK_INTERVAL)
        self._check_timer.timeout.connect(self.check_quiet)
        self._check_timer.start()
        self.changed.emit()
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """
        Stops listening, and drops whatever is connected.

        """
        if self._server is None:
            return
        self._close()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def port(self) -> int | None:
        """
        Gives the port.

        Returns:
            The port, or None when it is not listening.

        """
        return self._server.serverPort() if self._server is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def source(self) -> Source | None:
        """
        Gives the application which connected last.

        Returns:
            The source, or None. It is still given once it has gone, as its last pose
            may not have been used yet.

        """
        return self._source

    # ------------------------------------------------------------------------------------------------------------------
    def is_receiving(self) -> bool:
        """
        Says whether an application is connected and can be heard. It can when nothing
        moves, as it then still says that it is there.

        Returns:
            True if there is.

        """
        return self._source_socket is not None and not self._is_quiet

    # ------------------------------------------------------------------------------------------------------------------
    def check_quiet(self) -> None:
        """
        Looks at how long ago the source was heard. One which is stuck, such as while it
        opens a file, stays connected and carries on when it can.

        """
        is_quiet = time.monotonic() - self._last_heard > protocol.SILENCE
        if self._source_socket is not None and is_quiet != self._is_quiet:
            self._is_quiet = is_quiet
            self.changed.emit()

    # -- Connections
    # ------------------------------------------------------------------------------------------------------------------
    def _close(self) -> None:
        """
        Closes everything, without saying so.

        """
        if self._server is None:
            return
        for socket in list(self._sockets):
            self._forget(socket=socket)
        self._check_timer.stop()
        self._check_timer = None
        self._server.close()
        self._server.deleteLater()
        self._server = None
        self._source = None

    # ------------------------------------------------------------------------------------------------------------------
    def _forget(self, socket: Any) -> None:
        """
        Closes a connection, without saying so.

        Args:
            socket: The connection, which may already have gone.

        """
        if self._sockets.pop(socket, None) is None:
            return
        if socket is self._source_socket:
            self._source_socket = None

        # -- It is out of the list, so what these call does nothing
        socket.abort()
        socket.deleteLater()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_new_connection(self) -> None:
        """
        Takes every connection which is waiting. It counts once it has said hello.

        """
        while self._server is not None and self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()

            # -- Not one which belongs to the server, as both are deleted by hand
            socket.setParent(None)
            self._sockets[socket] = protocol.LineBuffer()
            socket.readyRead.connect(lambda held=socket: self._on_ready_read(socket=held))
            socket.disconnected.connect(lambda held=socket: self._on_disconnected(socket=held))

            # -- It may have sent something before it was connected to
            self._on_ready_read(socket=socket)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_disconnected(self, socket: Any) -> None:
        """
        Forgets a connection which was closed at the other end.

        Args:
            socket: The connection.

        """
        was_source = socket is self._source_socket
        self._forget(socket=socket)
        if was_source:
            self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_ready_read(self, socket: Any) -> None:
        """
        Handles everything which has arrived.

        Args:
            socket: The connection.

        """
        if socket not in self._sockets:
            return

        has_moved = False
        try:
            for line in self._sockets[socket].feed(data=socket.readAll().data()):
                has_moved |= self._handle(socket=socket, message=protocol.decode(line=line))

                # -- Whatever is after a bye does not matter
                if socket not in self._sockets:
                    break
        except protocol.ProtocolError as error:
            # -- Nothing which comes after can be trusted
            was_source = socket is self._source_socket
            self._forget(socket=socket)
            self.refused.emit(f"A connection was turned away, as {error}")
            if was_source:
                self.changed.emit()
            return

        # -- Several poses can arrive together, of which only the last is of use
        if has_moved:
            self.pose_received.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _handle(self, socket: Any, message: dict[str, Any]) -> bool:
        """
        Handles a message.

        Args:
            socket: The connection.
            message: The message, which has been checked.

        Returns:
            True if bones have moved, or amounts have changed.

        """
        kind = message["type"]
        if kind == "hello":
            self._on_hello(socket=socket, message=message)
            return False

        # -- These are on a connection of their own, and do not make that the source
        requested = {
            "pull_skin": self.pull_requested,
            "open_scene": self.scene_sent,
        }
        if kind in requested:
            requested[kind].emit(message["request"], protocol.HOSTS[message["host"]])
            return False

        if socket is not self._source_socket:
            raise protocol.ProtocolError("it did not say hello")

        self._last_heard = time.monotonic()
        self.check_quiet()
        if kind == "bye":
            self._on_disconnected(socket=socket)
            return False
        if kind != "pose":
            return False

        # -- Those which are not in the hello have no parent to be relative to
        self._source.pose.update(
            {
                name: matrix
                for name, matrix in message["bones"].items()
                if name in self._source.parents
            },
        )
        known = set(self._source.targets)
        self._source.amounts.update(
            {
                (mesh_name, target_name): amount
                for mesh_name, amounts in message["targets"].items()
                for target_name, amount in amounts.items()
                if (mesh_name, target_name) in known
            },
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _on_hello(self, socket: Any, message: dict[str, Any]) -> None:
        """
        Makes a connection the source.

        Args:
            socket: The connection.
            message: The message.

        """
        for other in list(self._sockets):
            if other is not socket:
                self._forget(socket=other)

        log.info(f"{message['host']} {message.get('host_version')} connected with {len(message['bones'])} bones")
        self._source = Source(
            label=protocol.HOSTS[message["host"]],
            parents=message["bones"],
            targets=[
                (mesh_name, target_name)
                for mesh_name, target_names in message["targets"].items()
                for target_name in target_names
            ],
        )
        self._source_socket = socket
        self._last_heard = time.monotonic()
        self._is_quiet = False
        self.changed.emit()
        self.connected.emit(self._source)
