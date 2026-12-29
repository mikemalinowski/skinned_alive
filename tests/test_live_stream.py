"""
Tests the live stream, with the code which the plugins for Maya and Blender send with on
the other end of a real connection.
"""
import os
import runpy
import socket
import sys
import types
from unittest import mock

import numpy as np
import pytest
from Qt import QtCore, QtTest, QtWidgets

import skinned_alive
import stylecheck
from skinned_alive import MessageKind, preferences, undo_stack
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.extensions.translators.base import translator_factory
from skinned_alive.extensions.tools.plugins.live_stream import protocol, pull, server, tool as live_stream
from skinned_alive.lib import Matrix3, Matrix4
from skinned_alive.testing import add_to_stack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DCC_PLUGINS = os.path.join(ROOT, "dcc_plugins")
sys.path[:0] = [os.path.join(DCC_PLUGINS, "shared"), os.path.join(ROOT, "scripts")]

import build_dcc_plugins  # noqa: E402
import stream_client  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------------
def matrix(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=1.0):
    """
    Makes a matrix.

    Args:
        position: The position.
        rotation: The rotation, in degrees.
        scale: The scale.

    Returns:
        The Matrix4.

    """
    return Matrix4.compose(
        position=position,
        rotation=Matrix3.from_euler(euler=rotation, order="xyz"),
        scale=(scale, scale, scale),
    )


# ----------------------------------------------------------------------------------------------------------------------
def numbers(value):
    """
    Turns a matrix into what is sent.

    Args:
        value: The Matrix4.

    Returns:
        The 16 numbers.

    """
    return np.asarray(value).ravel().tolist()


# ----------------------------------------------------------------------------------------------------------------------
def wait_until(condition, milliseconds=3000):
    """
    Lets Qt run until something is so.

    Args:
        condition: Says whether it is.
        milliseconds: How long to wait at most.

    Returns:
        Whether it came about.

    """
    timer = QtCore.QElapsedTimer()
    timer.start()
    while not condition() and timer.elapsed() < milliseconds:
        QtTest.QTest.qWait(2)
    return bool(condition())


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def qt_application():
    """
    Gives the QApplication, whose event loop the connection needs.

    """
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def bones(app):
    """
    Adds a group with a chain of three bones below it, which have been moved about.

    """
    group = app.scene().add_item("transform")
    group.set_name("group")
    group.set_matrix(matrix(position=(5.0, 1.0, 0.0), rotation=(0.0, 30.0, 0.0)), "base")
    result, parent = {}, group
    for index, name in enumerate(("hip", "knee", "foot")):
        bone = app.scene().add_item("bone")
        bone.set_name(name)
        bone.set_parent(parent)
        bone.set_matrix(matrix(position=(0.0, 10.0 + index, 0.0), rotation=(10.0 * index, 0.0, 20.0)), "base")
        result[name] = parent = bone
    undo_stack().clear()
    return result


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def messages(app):
    """
    Collects what the user is told.

    """
    result = []
    app.message_sent.connect(result.append)
    return result


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stream(app, bones):
    """
    Gives the tool, listening on a port which nothing else uses.

    """
    with socket.socket() as free:
        free.bind((protocol.ADDRESS, 0))
        preferences.set_preference(preference_id=live_stream.PORT, value=free.getsockname()[1])
    tool = app.tool("live_stream")
    assert tool.start()
    yield tool
    tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def client():
    """
    Gives the end which is in Maya or Blender.

    """
    result = stream_client.StreamClient()
    yield result
    result.close()


# ----------------------------------------------------------------------------------------------------------------------
def connect(stream, client, parents=None, targets=None):
    """
    Connects, and waits for Skinned Alive to see it.

    Args:
        stream: The tool.
        client: The client.
        parents: The bones, or None for those of the scene.
        targets: The blendshape targets, or None for none.

    """
    parents = {"hip": None, "knee": "hip", "foot": "knee"} if parents is None else parents
    assert client.connect(
        port=preferences.get_preference(preference_id=live_stream.PORT),
        host="maya",
        host_version="2025",
        parents=parents,
        targets=targets,
    ), client.status
    assert wait_until(stream.is_connected)


# ----------------------------------------------------------------------------------------------------------------------
def pose(turn=0.0):
    """
    Makes where the bones are in the other application.

    Args:
        turn: How far each is turned, in degrees.

    Returns:
        {name: Matrix4 in the world}.

    """
    hip = matrix(position=(1.0, 90.0, 3.0), rotation=(turn, 5.0, 0.0))
    knee = hip @ matrix(position=(0.0, -40.0, 1.0), rotation=(0.0, turn, 12.0))
    return {
        "hip": hip,
        "knee": knee,
        "foot": knee @ matrix(position=(0.0, -42.0, 0.0), rotation=(33.0, 0.0, turn)),
    }


# ----------------------------------------------------------------------------------------------------------------------
def send(client, worlds, amounts=None):
    """
    Sends a pose.

    Args:
        client: The client.
        worlds: {name: Matrix4 in the world}.
        amounts: {mesh: {target: amount}}, or None for none.

    """
    client.send_pose(
        worlds={
            name: numbers(world)
            for name, world in worlds.items()
        },
        amounts=amounts,
    )


# ----------------------------------------------------------------------------------------------------------------------
def is_posed(bones, worlds):
    """
    Says whether the bones of the scene are where they should be.

    Args:
        bones: {name: item}.
        worlds: {name: Matrix4 in the world}.

    Returns:
        True if they are.

    """
    return all(
        bones[name].world_matrix().is_close(world, tolerance=1e-4)
        for name, world in worlds.items()
    )


# -- The layer
# ----------------------------------------------------------------------------------------------------------------------
def test_the_layer_is_one_undo_step(stream, app, bones):
    """
    Listening adds the layer above the bind transforms, which moves nothing. An undo takes
    it away again, and then it no longer listens.

    """
    assert bones["knee"].layers() == ["base", "Live Stream"]
    assert stream.layer_name() == "Live Stream"

    skinned_alive.undo()
    assert bones["knee"].layers() == ["base"]
    assert wait_until(lambda: not stream.is_listening())
    assert not app.domain("connection").icon_overlays()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_layer_goes_below_the_others(app, bones):
    """
    The layer is below those which there were, and the active one stays as it is. It is
    used again the next time.

    """
    stack = app.scene().add_item("transform_stack")
    stack.add_layer("Offset")
    stack.set_active_layer("Offset")
    preferences.set_preference(preference_id=live_stream.PORT, value=47711)
    tool = app.tool("live_stream")
    for _ in range(2):
        assert tool.start()
        assert stack.layers() == ["Live Stream", "Offset"]
        assert stack.active_layer() == "Offset"
        tool.stop()


# -- Poses
# ----------------------------------------------------------------------------------------------------------------------
def test_the_bones_follow(stream, client, bones):
    """
    The bones end up where they are in the other application, although the root is below a
    group here and is not there. None of it can be undone.

    """
    undo_stack().mark_clean()
    connect(stream=stream, client=client)
    for turn in (0.0, 25.0, 140.0, -80.0):
        send(client=client, worlds=pose(turn=turn))
        assert wait_until(lambda: is_posed(bones=bones, worlds=pose(turn=turn))), turn
    assert not undo_stack().is_dirty


# ----------------------------------------------------------------------------------------------------------------------
def test_other_layers_are_added_to_it(stream, client, app, bones):
    """
    What is on a layer above is on top of the pose, and the bind transforms do not change.

    """
    stack = next(iter(app.scene().items_with_traits("transform_stack")))
    stack.add_layer("Offset")
    offset = matrix(position=(0.0, 0.0, 7.0))
    bones["foot"].set_matrix(offset, "Offset")
    bind = bones["foot"].matrix("base")
    connect(stream=stream, client=client)
    worlds = pose(turn=40.0)
    send(client=client, worlds=worlds)
    worlds["foot"] = worlds["foot"] @ offset
    assert wait_until(lambda: is_posed(bones=bones, worlds=worlds))
    assert bones["foot"].matrix("base") == bind


# ----------------------------------------------------------------------------------------------------------------------
def test_a_layer_below_is_allowed_for(stream, client, app, bones):
    """
    The layer can be moved above another one, and renamed, and the bones still end up in
    the same place.

    """
    stack = next(iter(app.scene().items_with_traits("transform_stack")))
    stack.add_layer("Below")
    stack.set_layer_index("Below", 0)
    stack.set_layer_alpha("Below", 0.5)
    stack.rename_layer("Live Stream", "Mocap")
    bones["knee"].set_matrix(matrix(position=(3.0, 0.0, 0.0), rotation=(0.0, 50.0, 0.0)), "Below")
    assert stream.layer_name() == "Mocap"
    connect(stream=stream, client=client)
    send(client=client, worlds=pose(turn=15.0))
    assert wait_until(lambda: is_posed(bones=bones, worlds=pose(turn=15.0)))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_with_another_parent(stream, client, bones):
    """
    A bone which has another parent in the other application is still in the right place,
    also when only its parent moves.

    """
    connect(stream=stream, client=client, parents={"hip": None, "knee": "hip", "foot": "hip"})
    for turn in (10.0, 60.0):
        worlds = pose()
        hip = matrix(rotation=(0.0, 0.0, turn))
        worlds = {
            name: hip @ world
            for name, world in worlds.items()
        }
        send(client=client, worlds=worlds)
        assert wait_until(lambda: is_posed(bones=bones, worlds=worlds))


# ----------------------------------------------------------------------------------------------------------------------
def test_the_last_pose_stays(stream, client, bones):
    """
    A pose which is followed by a disconnect at once is still used, and stays when the
    tool stops.

    """
    connect(stream=stream, client=client)
    send(client=client, worlds=pose(turn=77.0))
    client.close()
    assert wait_until(lambda: is_posed(bones=bones, worlds=pose(turn=77.0)))
    assert wait_until(lambda: not stream.is_connected())
    stream.stop()
    assert is_posed(bones=bones, worlds=pose(turn=77.0))


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_last_of_many_is_used(stream, client, bones, monkeypatch):
    """
    Poses which arrive while something else goes on are not all shown afterwards.

    """
    connect(stream=stream, client=client)
    applied = []
    original = stream._apply
    monkeypatch.setattr(stream, "_apply", lambda: (applied.append(None), original()))
    for turn in range(100):
        send(client=client, worlds=pose(turn=float(turn)))
    assert wait_until(lambda: is_posed(bones=bones, worlds=pose(turn=99.0)))
    assert len(applied) < 20


# -- Names
# ----------------------------------------------------------------------------------------------------------------------
def test_a_namespace_does_not_have_to_match(stream, client, bones, messages):
    """
    A bone is found without its namespace, and the user is told of those which are only
    in one of the two.

    """
    connect(stream=stream, client=client, parents={"hero:hip": None, "hero:knee": "hero:hip", "hero:tail": None})
    worlds = {
        f"hero:{name}": world
        for name, world in pose(turn=9.0).items()
        if name != "foot"
    }
    send(client=client, worlds=worlds | {"hero:tail": matrix()})
    assert wait_until(lambda: is_posed(bones={
        f"hero:{name}": item
        for name, item in bones.items()
    }, worlds=worlds))
    assert messages[-1].kind is MessageKind.PARTIAL
    assert "Maya is connected and poses 2 bones" in messages[-1].text
    assert "hero:tail" in messages[-1].text and "foot" in messages[-1].text


# ----------------------------------------------------------------------------------------------------------------------
def test_no_bones_in_common(stream, client, messages):
    """
    The user is told when nothing will move.

    """
    connect(stream=stream, client=client, parents={"other": None})
    assert messages[-1].kind is MessageKind.REFUSAL
    send(client=client, worlds={"other": matrix()})
    QtTest.QTest.qWait(30)


# -- Connecting
# ----------------------------------------------------------------------------------------------------------------------
def test_what_the_icon_shows(stream, client, app, monkeypatch):
    """
    The icon pulses while it waits, and does not while something is connected, even if
    nothing moves. It waits again when that is quiet for too long, until it is heard.

    """
    domain = app.domain("connection")
    assert stream.domain() is domain

    def overlay():
        """
        Gives what is over the icon.

        Returns:
            The overlay.

        """
        return domain.icon_overlays()["live_stream"]

    assert (overlay().colour, overlay().pulse) == (live_stream.WAITING_COLOUR, True)
    connect(stream=stream, client=client)
    assert (overlay().colour, overlay().pulse) == (live_stream.CONNECTED_COLOUR, False)

    monkeypatch.setattr(protocol, "SILENCE", 0.05)
    assert wait_until(lambda: overlay().pulse)
    monkeypatch.setattr(protocol, "SILENCE", 5.0)
    send(client=client, worlds=pose())
    assert wait_until(lambda: not overlay().pulse)

    client.close()
    assert wait_until(lambda: overlay().pulse)
    stream.stop()
    assert not domain.icon_overlays()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_newest_takes_over(stream, client):
    """
    Another application which connects is the one which is listened to.

    """
    connect(stream=stream, client=client)
    other = stream_client.StreamClient()
    first = stream._server.source()
    connect(stream=stream, client=other)
    assert wait_until(lambda: stream._server.source() is not first)
    assert stream.is_connected()

    def is_told():
        """
        Sends to the one which was replaced.

        Returns:
            True once it knows.

        """
        send(client=client, worlds=pose(turn=np.random.uniform(0.0, 90.0)))
        return not client.is_connected()

    assert wait_until(is_told)
    assert stream.is_connected()
    other.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_port_which_is_in_use(app, bones, messages):
    """
    It says so when the port is in use, and leaves the scene alone.

    """
    first = server.StreamServer()
    assert first.listen(port=0) == ""
    preferences.set_preference(preference_id=live_stream.PORT, value=first.port())
    tool = app.tool("live_stream")
    assert not tool.start()
    assert messages[-1].kind is MessageKind.REFUSAL
    assert bones["hip"].layers() == ["base"]
    first.stop()
    assert tool.start()
    tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_changing_the_port(stream, client):
    """
    The port can be changed while it listens, and stays as it was when the new one can not
    be used.

    """
    before = stream._server.port()
    busy = server.StreamServer()
    busy.listen(port=0)
    assert not stream.set_port(port=busy.port())
    assert stream._server.port() == before
    assert preferences.get_preference(preference_id=live_stream.PORT) == before

    free = busy.port()
    busy.stop()
    assert stream.set_port(port=free)
    connect(stream=stream, client=client)


# ----------------------------------------------------------------------------------------------------------------------
def test_another_scene_stops_it(stream, app):
    """
    Opening another scene stops it, as the bones there may be others.

    """
    app.new()
    assert not stream.is_listening()
    assert not app.domain("connection").icon_overlays()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "line",
    [
        b"GET / HTTP/1.1",
        b"[]",
        b'{"type": "export_skin"}',
        b'{"type": "pose", "bones": {}}',
        b'{"type": "pull_skin"}',
        b'{"type": "open_scene", "version": 2, "host": "maya", "request": "../../scene"}',
        b'{"type": "pull_skin", "version": 1, "host": "maya", "request": "0123456789abcdef0123456789abcdef"}',
        b'{"type": "pull_skin", "version": 2, "host": "maya", "request": "../../weights"}',
        b'{"type": "pull_skin", "version": 2, "host": "maya", "request": []}',
        b'{"type": "hello", "version": 1, "host": "maya", "bones": {}}',
        b'{"type": "hello", "version": 2, "host": [], "bones": {}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {"a": "b", "b": "a"}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {"a": []}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {"a": null}}\n'
        b'{"type": "pose", "bones": {"a": [NaN, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {"a": null}}\n'
        b'{"type": "pose", "bones": {"a": [1, 2]}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {}, "targets": []}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {}, "targets": {"body": [1]}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {}, "targets": {"body": ["smile"]}}\n'
        b'{"type": "pose", "bones": {}, "targets": {"body": {"smile": NaN}}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {}, "targets": {"body": ["smile"]}}\n'
        b'{"type": "pose", "bones": {}, "targets": {"body": {"smile": "1"}}}',
        b'{"type": "hello", "version": 2, "host": "maya", "bones": {}, "targets": {"body": ["smile"]}}\n'
        b'{"type": "pose", "bones": {}, "targets": {"body": 1}}',
    ],
)
def test_nonsense_is_turned_away(stream, messages, line):
    """
    Anything which is not from one of the plugins is dropped, and it goes on listening.

    Args:
        line: What is sent.

    """
    with socket.create_connection((protocol.ADDRESS, stream._server.port())) as other:
        other.sendall(line + b"\n")
        assert wait_until(lambda: messages)
    assert "turned away" in messages[-1].text
    assert stream.is_listening()
    assert not stream.is_connected()


# -- Blendshapes
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def blendshape(app, bones):
    """
    Gives a blendshape with the targets "smile" and "blink" on a mesh called "body", where
    the user has set the first to 0.25.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_name("body")
    mesh.set_faces(vertex_positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
    item = app.scene().add_item("blendshape")
    add_to_stack(mesh=mesh, deformer=item)
    raised = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    item.add_target("smile", raised, amount=0.25)
    item.add_target("blink", raised)
    undo_stack().clear()
    return item.trait("blendshape")


# ----------------------------------------------------------------------------------------------------------------------
def amounts_of(blendshape):
    """
    Gives the amount of every target, as {name: amount}.

    """
    return {
        name: pytest.approx(blendshape.get_target_amount(name))
        for name in blendshape.targets()
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_the_amounts_follow(blendshape, stream, client, messages):
    """
    The targets follow with the bones or without them, and the mesh with the targets. The
    user is told of a target which is not in the scene. A namespace does not matter.

    """
    connect(stream=stream, client=client, targets={"hero:body": ["smile", "blink", "wink"]})
    assert messages[-1].kind is MessageKind.PARTIAL
    assert "poses 3 bones and 2 blendshape targets" in messages[-1].text
    assert "targets wink" in messages[-1].text

    send(client=client, worlds=pose(), amounts={"hero:body": {"smile": 0.5, "blink": 0.0, "wink": 1.0}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.0})
    send(client=client, worlds=pose(), amounts={"hero:body": {"smile": 0.5, "blink": 0.75, "wink": 1.0}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.75})
    assert blendshape.item().mesh().get_deformed_positions()[2][2] == pytest.approx(1.25)
    assert blendshape.amount_parameter("smile").is_driven()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_last_amounts_stay(blendshape, stream, client, bones):
    """
    Losing the connection holds them, connecting again carries on, and stopping keeps them
    as one undo step, which goes back to what the user had. They can then be changed.

    """
    before = len(undo_stack().undo_labels)
    connect(stream=stream, client=client, targets={"body": ["smile", "blink"]})
    send(client=client, worlds=pose(), amounts={"body": {"smile": 0.5, "blink": 0.75}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.75})
    client.close()
    assert wait_until(lambda: not stream.is_connected())
    assert amounts_of(blendshape) == {"smile": 0.5, "blink": 0.75}
    assert blendshape.amount_parameter("smile").is_driven()

    connect(stream=stream, client=client, targets={"body": ["smile", "blink"]})
    send(client=client, worlds=pose(), amounts={"body": {"smile": 1.0, "blink": 0.75}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 1.0, "blink": 0.75})
    assert len(undo_stack().undo_labels) == before

    stream.stop()
    assert amounts_of(blendshape) == {"smile": 1.0, "blink": 0.75}
    assert not blendshape.amount_parameter("smile").is_driven()
    assert len(undo_stack().undo_labels) == before + 1
    skinned_alive.undo()
    assert amounts_of(blendshape) == {"smile": 0.25, "blink": 0.0}
    skinned_alive.redo()
    assert amounts_of(blendshape) == {"smile": 1.0, "blink": 0.75}


# ----------------------------------------------------------------------------------------------------------------------
def test_targets_which_are_no_longer_sent(blendshape, stream, client):
    """
    When another skeleton connects without a target, it keeps its last amount and is free.

    """
    connect(stream=stream, client=client, targets={"body": ["smile", "blink"]})
    send(client=client, worlds=pose(), amounts={"body": {"smile": 0.5, "blink": 0.75}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.75})
    client.close()
    assert wait_until(lambda: not stream.is_connected())
    connect(stream=stream, client=client, targets={"body": ["smile"]})
    assert amounts_of(blendshape) == {"smile": 0.5, "blink": 0.75}
    assert blendshape.amount_parameter("smile").is_driven()
    assert not blendshape.amount_parameter("blink").is_driven()


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_the_layer_lets_go_of_the_amounts(blendshape, stream, client):
    """
    They go back to what the user had, as the bones do, and nothing is recorded.

    """
    connect(stream=stream, client=client, targets={"body": ["smile"]})
    send(client=client, worlds=pose(), amounts={"body": {"smile": 0.5}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.0})
    stream._stack.remove_layer(live_stream.LAYER_NAME)
    steps = len(undo_stack().undo_labels)
    assert wait_until(lambda: not stream.is_listening())
    assert amounts_of(blendshape) == {"smile": 0.25, "blink": 0.0}
    assert len(undo_stack().undo_labels) == steps


# ----------------------------------------------------------------------------------------------------------------------
def test_a_target_changed_during_the_stream(blendshape, stream, client):
    """
    One which is renamed still follows. One which something else drives is left alone, and
    so is one a script takes over.

    """
    other = parameter_factory().request("float")(value=0.125)
    other.connect(blendshape.amount_parameter("blink"))
    connect(stream=stream, client=client, targets={"body": ["smile", "blink"]})
    send(client=client, worlds=pose(), amounts={"body": {"smile": 0.5, "blink": 0.75}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.125})

    blendshape.rename_target("smile", "grin")
    send(client=client, worlds=pose(), amounts={"body": {"smile": 0.75}})
    assert wait_until(lambda: amounts_of(blendshape) == {"grin": 0.75, "blink": 0.125})

    other.connect(blendshape.amount_parameter("grin"), force=True)
    stream.stop()
    assert amounts_of(blendshape) == {"grin": 0.125, "blink": 0.125}
    assert blendshape.amount_parameter("blink").driving_parameter() is other


# ----------------------------------------------------------------------------------------------------------------------
def test_only_targets_in_common(blendshape, stream, client, messages):
    """
    The amounts can follow when none of the bones are the same.

    """
    connect(stream=stream, client=client, parents={"other": None}, targets={"body": ["smile"]})
    assert messages[-1].kind is MessageKind.PARTIAL
    send(client=client, worlds={"other": matrix()}, amounts={"body": {"smile": 1.0}})
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 1.0, "blink": 0.0})


# ----------------------------------------------------------------------------------------------------------------------
def test_the_client_only_sends_amounts_which_changed(stream, client, monkeypatch):
    """
    One which did not go is sent again, and one which is not a number never is.

    """
    sent = []
    connect(stream=stream, client=client, targets={"body": ["a", "b"]})
    assert client.status == "Connected with 3 bones and 2 blendshape targets"
    works = [True, False, True, True]
    monkeypatch.setattr(client, "_send", lambda message: (sent.append(message), works.pop(0))[1])
    for amounts in ({"a": 0.0, "b": 1.0}, {"a": 0.5, "b": 1.0}, {"a": 0.5, "b": float("nan")}, {"a": 0.5, "b": 1.0}):
        send(client=client, worlds=pose(), amounts={"body": amounts})
    assert [
        message["targets"]
        for message in sent
    ] == [{"body": {"a": 0.0, "b": 1.0}}, {"body": {"a": 0.5}}, {"body": {"a": 0.5}}]
    assert sent[-1]["bones"] == {}


# -- Pulling the skins
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def exchange_folder(tmp_path, monkeypatch):
    """
    Keeps the answers out of the real app data.

    """
    monkeypatch.setenv("APPDATA", str(tmp_path))
    return tmp_path / "skinned_alive" / "exchange"


# ----------------------------------------------------------------------------------------------------------------------
def add_skinned_mesh(app, bones, name, rows):
    """
    Adds a triangle which is skinned to the hip and the knee.

    Args:
        app: The app.
        bones: The bones, by name.
        name: The name of the mesh.
        rows: The weights of each vertex.

    Returns:
        The mesh item.

    """
    mesh, skin = app.scene().add_item("mesh"), app.scene().add_item("skin")
    mesh.set_name(name)
    mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    add_to_stack(mesh=mesh, deformer=skin)
    for bone in ("hip", "knee"):
        skin.add_bone(bones[bone])
    skin.set_weights(rows)
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
def pulled(stream):
    """
    Asks for the skins as a plugin does, and waits for the answer.

    Args:
        stream: The tool.

    Returns:
        What the file has for each mesh, or None, and the status.

    """
    asked, answers = stream_client.SkinPull(), []
    assert asked.start(port=stream._server.port(), host="maya"), asked.status

    def is_answered():
        """
        Looks for the answer.

        Returns:
            True once there is one.

        """
        if asked.is_waiting():
            answers.append(asked.take())
        return not asked.is_waiting()

    assert wait_until(is_answered)
    return answers[-1], asked.status


# ----------------------------------------------------------------------------------------------------------------------
def test_every_skin_is_pulled(stream, client, app, bones, messages, exchange_folder):
    """
    Every skinned mesh is in the answer, also one which is hidden, and nothing is left
    behind. What is streaming goes on.

    """
    rows = [[1.0, 0.0], [0.25, 0.75], [0.5, 0.5]]
    add_skinned_mesh(app=app, bones=bones, name="body", rows=rows)
    add_skinned_mesh(app=app, bones=bones, name="hidden", rows=rows).set_visibility(False)
    app.scene().add_item("mesh").set_name("bare")
    connect(stream=stream, client=client)

    meshes, _ = pulled(stream=stream)
    assert sorted(mesh["name"] for mesh in meshes) == ["body", "hidden"]
    assert meshes[0]["bones"] == ["hip", "knee"]
    assert meshes[0]["weights"] == [[[0, 1.0]], [[0, 0.25], [1, 0.75]], [[0, 0.5], [1, 0.5]]]
    assert messages[-1].kind is MessageKind.SUCCESS and "2 meshes" in messages[-1].text
    assert not list(exchange_folder.iterdir())

    send(client=client, worlds=pose(turn=20.0))
    assert wait_until(lambda: is_posed(bones=bones, worlds=pose(turn=20.0)))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_pull_says_why_there_is_nothing(stream, app, bones, messages, exchange_folder, monkeypatch):
    """
    The plugin is told why, rather than left to wait, also when the file can not be
    written.

    """
    meshes, status = pulled(stream=stream)
    assert meshes is None and "no skinned meshes" in status
    assert messages[-1].kind is MessageKind.REFUSAL

    add_skinned_mesh(app=app, bones=bones, name="body", rows=[[1.0, 0.0]] * 3)
    files = skinned_alive.library("weight_files")
    monkeypatch.setattr(files, "save", mock.Mock(side_effect=OSError(28, "No space left on device")))
    meshes, status = pulled(stream=stream)
    assert meshes is None and "No space left on device" in status
    assert not list(exchange_folder.iterdir())


# ----------------------------------------------------------------------------------------------------------------------
def test_answers_which_nothing_took_are_removed(app, exchange_folder):
    """
    An old answer is removed by the next one, and nothing else in the folder is.

    """
    exchange_folder.mkdir(parents=True)
    old, recent, other = exchange_folder / f"{'a' * 32}.weights", exchange_folder / f"{'b' * 32}.txt", exchange_folder / "mine.txt"
    for path in (old, recent, other):
        path.write_text("")
    for path in (old, other):
        os.utime(path, (0, 0))
    pull.answer(request="c" * 32, meshes=[])
    assert not old.exists()
    assert recent.exists() and other.exists()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_pull_gives_up(exchange_folder):
    """
    It stops waiting when no answer comes, or one which can not be read, and does not
    start when nothing listens.

    """
    now = [0.0]
    asked = stream_client.SkinPull(clock=lambda: now[0])
    listening = server.StreamServer()
    listening.listen(port=0)
    port = listening.port()
    assert asked.start(port=port, host="maya")
    assert asked.take() is None and asked.is_waiting()
    now[0] = stream_client.PULL_TIMEOUT + 1.0
    assert asked.take() is None and not asked.is_waiting()
    assert "did not answer" in asked.status

    assert asked.start(port=port, host="maya")
    exchange_folder.mkdir(parents=True)
    (exchange_folder / f"{os.path.basename(asked._path)}.weights").write_text("{}")
    assert asked.take() is None and not asked.is_waiting()
    assert "could not be read" in asked.status

    listening.stop()
    assert not asked.start(port=port, host="maya")
    assert str(port) in asked.status


# -- Opening a scene which was sent
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def send_scene(stream, app, exchange_folder):
    """
    Gives a function which sends a scene with one mesh, as the plugin of Maya does.

    """
    def send_it(content=None, has_mesh=True):
        """
        Leaves a file and asks for it to be opened.

        Args:
            content: What is in the file, or None for an FBX.
            has_mesh: Whether the FBX has the mesh, or only the bone.

        """
        exchange_folder.mkdir(parents=True, exist_ok=True)
        request = "d" * 32
        path = exchange_folder / f"{request}{stream_client.SCENE_EXTENSION}"
        if content is None:
            other = skinned_alive.Scene()
            if has_mesh:
                mesh = other.add_item("mesh")
                mesh.set_name("sent")
                mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
            other.add_item("bone").set_name("hip")
            translator = translator_factory().resolve_translator(str(path), "write")
            assert translator.save(filepath=str(path), scene=other)
        else:
            path.write_text(content)
        undo_stack().mark_clean()
        assert not stream_client.send_request(
            kind="open_scene",
            request=request,
            port=stream._server.port(),
            host="maya",
        )

    return send_it


# ----------------------------------------------------------------------------------------------------------------------
def is_sent_scene(app):
    """
    Says whether the scene is the one which was sent.

    Args:
        app: The app.

    Returns:
        True if it is.

    """
    return [
        mesh.name()
        for mesh in app.scene().items_with_traits("mesh")
    ] == ["sent"]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_sent_scene_is_opened(stream, client, app, messages, exchange_folder, send_scene):
    """
    It replaces the scene and is not unsaved. It goes on listening, on a layer of the new
    scene, and what streams then moves the bones there.

    """
    connect(stream=stream, client=client)
    send_scene()
    assert wait_until(lambda: is_sent_scene(app=app))
    assert messages[-1].text == "Opened 1 mesh from Maya as a new scene"
    assert not app.is_dirty() and not undo_stack().can_undo and app.filepath() is None
    assert not list(exchange_folder.iterdir())
    assert stream.is_connected() and stream.layer_name() == "Live Stream"

    hip = next(iter(app.scene().items_with_traits("bone")))
    send(client=client, worlds=pose(turn=30.0))
    assert wait_until(lambda: is_posed(bones={"hip": hip}, worlds={"hip": pose(turn=30.0)["hip"]}))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_skeleton_can_be_sent_alone(messages, send_scene):
    """
    The message counts its bones, as there are no meshes.

    """
    send_scene(has_mesh=False)
    assert wait_until(lambda: messages and "from Maya" in messages[-1].text)
    assert messages[-1].text == "Opened 1 bone from Maya as a new scene"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("answer", [True, False, None])
def test_a_sent_scene_does_not_lose_changes(stream, app, bones, messages, exchange_folder, send_scene, answer):
    """
    The user is asked about unsaved changes. With nothing to ask with, they are kept.

    Args:
        answer: What the user says, or None without anything to ask with.

    """
    if answer is not None:
        app.set_unsaved_changes_question(lambda: answer)
    send_scene()
    bones["hip"].set_name("changed")
    assert app.is_dirty()
    count = len(messages)
    assert wait_until(lambda: len(messages) > count)
    assert is_sent_scene(app=app) is bool(answer)
    assert not list(exchange_folder.iterdir())
    if not answer:
        assert messages[-1].kind is MessageKind.REFUSAL
        assert bones["hip"].name() == "changed" and stream.is_listening()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_sent_scene_waits_for_no_dialog(app, messages, send_scene, monkeypatch):
    """
    Nothing is replaced below a dialog, such as the one which saves the scene.

    """
    monkeypatch.setattr(QtWidgets.QApplication, "activeModalWidget", staticmethod(lambda: object()))
    send_scene()
    assert wait_until(lambda: messages and "dialog" in messages[-1].text)
    assert not is_sent_scene(app=app)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_sent_scene_which_can_not_be_opened(stream, app, bones, messages, exchange_folder, send_scene):
    """
    The user is told, and the scene stays as it is.

    """
    send_scene(content="nonsense")
    assert wait_until(lambda: messages and "could not be opened" in messages[-1].text)
    assert messages[-1].kind is MessageKind.REFUSAL
    assert bones["hip"] in app.scene().all_items()
    assert stream.layer_name() == "Live Stream"
    assert not list(exchange_folder.iterdir())


# -- The widget
# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget(app, bones):
    """
    The button starts and stops it, and the port can be typed.

    """
    tool = app.tool("live_stream")
    widget = tool.ui()
    button = next(
        child
        for child in widget.findChildren(QtWidgets.QToolButton)
        if child.accessibleName() == "Connect"
    )
    options = tool.port_ui()
    field = options.findChild(QtWidgets.QSpinBox)
    assert field.value() == protocol.DEFAULT_PORT
    field.setValue(47713)
    assert preferences.get_preference(preference_id=live_stream.PORT) == 47713

    button.click()
    assert tool.is_listening() and button.isChecked()
    button.click()
    assert not tool.is_listening() and not button.isChecked()


# -- The plugins
# ----------------------------------------------------------------------------------------------------------------------
def test_the_client_only_sends_what_moved(stream, client, monkeypatch):
    """
    Nothing is sent for a bone which is still, but now and then it says that it is there.

    """
    sent = []
    connect(stream=stream, client=client)
    original = client._send
    monkeypatch.setattr(client, "_send", lambda message: (sent.append(message), original(message=message))[1])
    worlds = pose()
    send(client=client, worlds=worlds)
    send(client=client, worlds=worlds)
    worlds["foot"] = worlds["foot"] @ matrix(rotation=(5.0, 0.0, 0.0))
    send(client=client, worlds=worlds)
    assert [
        list(message["bones"])
        for message in sent
    ] == [["hip", "knee", "foot"], ["foot"]]

    client._last_send -= stream_client.HEARTBEAT
    send(client=client, worlds=worlds)
    assert sent[-1] == {"type": "alive"}


# ----------------------------------------------------------------------------------------------------------------------
def test_the_client_when_nothing_listens(client):
    """
    It says so when Skinned Alive does not listen, and is not connected.

    """
    with socket.socket() as free:
        free.bind((protocol.ADDRESS, 0))
        port = free.getsockname()[1]
    assert not client.connect(port=port, host="maya", host_version="", parents={})
    assert str(port) in client.status


# ----------------------------------------------------------------------------------------------------------------------
def test_the_matrices_of_the_client():
    """
    What the client works out without numpy is the same as with it. Z up becomes Y up,
    and a scale of the space moves a bone without scaling it.

    """
    first = matrix(position=(1.0, 2.0, 3.0), rotation=(10.0, 20.0, 30.0), scale=2.0)
    second = matrix(position=(-4.0, 0.0, 9.0), rotation=(70.0, -20.0, 5.0))
    product = stream_client.multiply(first=numbers(first), second=numbers(second))
    assert np.allclose(product, numbers(first @ second))
    assert np.allclose(stream_client.inverse(matrix=numbers(first)), numbers(first.inverse()))
    assert stream_client.inverse(matrix=[0.0] * 16) is None
    assert stream_client.transposed(matrix=list(range(16))) == np.arange(16).reshape(4, 4).T.ravel().tolist()

    up = numbers(matrix(position=(0.0, 0.0, 5.0)))
    assert stream_client.placed(matrix=up, onto=stream_client.Z_UP_TO_Y_UP)[7] == 5.0

    space = numbers(matrix(scale=100.0))
    result = stream_client.placed(matrix=up, onto=space, scale=100.0)
    assert np.allclose(result, numbers(matrix(position=(0.0, 0.0, 500.0))))


# ----------------------------------------------------------------------------------------------------------------------
def test_both_ends_agree():
    """
    The numbers which are in both the client and Skinned Alive are the same.

    """
    assert stream_client.VERSION == protocol.VERSION
    assert stream_client.DEFAULT_PORT == protocol.DEFAULT_PORT
    assert stream_client.ADDRESS == protocol.ADDRESS
    assert stream_client.HEARTBEAT * 2 < protocol.SILENCE
    assert stream_client.exchange_folder() == protocol.exchange_folder()
    assert stream_client.REASON_EXTENSION == protocol.REASON_EXTENSION
    assert stream_client.SCENE_EXTENSION == protocol.SCENE_EXTENSION
    assert stream_client.WEIGHTS_EXTENSION == skinned_alive.library("weight_files").extension


# ----------------------------------------------------------------------------------------------------------------------
def test_the_plugins_are_up_to_date():
    """
    Each plugin has the shared code as it is now, and follows the style guide. If this
    fails, run scripts/build_dcc_plugins.py.

    """
    for path in build_dcc_plugins.PLUGINS:
        assert build_dcc_plugins.read(path=path) == build_dcc_plugins.built(path=path), path
    problems = stylecheck.check_folder(folder=DCC_PLUGINS)
    assert not problems, "\n".join(problems)


# -- The plugins, with something in the place of Maya and Blender
# ----------------------------------------------------------------------------------------------------------------------
class FakeHandle:
    """
    Stands for an MObjectHandle of Maya, whose joint always exists.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, node):
        """
        Does nothing.

        Args:
            node: Not used.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def isValid(self):  # noqa: N802
        """
        Says that the joint exists.

        Returns:
            True.

        """
        return True


# ----------------------------------------------------------------------------------------------------------------------
def test_the_maya_plugin(blendshape, stream, bones, monkeypatch):
    """
    The plugin sends what is selected in Maya, from Z up and with its matrices the other
    way round, on the port which was typed. The weights of the blendShape on the mesh go
    with it, multiplied by its envelope, but not those of a target mesh. It stops once a
    joint has gone.

    """
    worlds = pose(turn=35.0)
    turned = Matrix4(np.array(stream_client.Z_UP_TO_Y_UP).reshape(4, 4)).inverse()
    paths = {
        "|rig|ns:hip": "hip",
        "|rig|ns:hip|offset|ns:knee": "knee",
        "|rig|ns:hip|offset|ns:knee|ns:foot": "foot",
        "|rig|other|ns:foot": "foot",
    }
    dag_paths = {
        path: mock.Mock(
            **{
                "inclusiveMatrix.return_value": np.asarray(turned @ worlds[name]).T.ravel().tolist(),
                "isValid.return_value": True,
            },
        )
        for path, name in paths.items()
    }

    shape, history = "|geo|ns:body|ns:bodyShape", ["skin", "face", "other_face"]
    plugs = {
        "face.weight[0]": 0.5,
        "face.weight[2]": 1.0,
        "face.envelope": 0.5,
    }

    def list_nodes(*args, **kwargs):
        """
        Stands for cmds.ls, which finds the nodes of a type among those it is given.

        """
        if kwargs.get("selection"):
            return ["|rig"]
        if kwargs.get("type") == "blendShape":
            return ["face", "other_face"] if args[0] == history else []
        return args[0] if args and args[0] == [shape] else []

    cmds = mock.MagicMock()
    cmds.ls.side_effect = list_nodes
    cmds.listConnections.return_value = ["skin", "skin"]
    cmds.skinCluster.return_value = [shape]
    cmds.listHistory.return_value = history
    cmds.blendShape.side_effect = lambda node, **kwargs: [shape] if node == "face" else ["|smile|smileShape"]
    cmds.aliasAttr.return_value = ["smile", "weight[0]", "blink", "weight[2]"]
    cmds.listRelatives.return_value = list(reversed(paths))
    cmds.upAxis.return_value = "z"
    cmds.about.side_effect = lambda **kwargs: "2025" if "version" in kwargs else False
    cmds.window.side_effect = lambda *args, **kwargs: False
    api = mock.MagicMock()
    api.MObjectHandle = FakeHandle
    api.MPxCommand = object
    api.MSelectionList.return_value.add.side_effect = lambda path: mock.Mock(
        **{
            "getDagPath.return_value": dag_paths.get(path),
            "getPlug.return_value.asDouble.return_value": plugs.get(path),
        },
    )
    for name, module in {
        "maya": types.SimpleNamespace(cmds=cmds, mel=mock.MagicMock()),
        "maya.api": types.SimpleNamespace(OpenMaya=api, OpenMayaAnim=mock.MagicMock()),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    plugin = runpy.run_path(build_dcc_plugins.PLUGINS[0])
    plugin["initializePlugin"](None)
    plugin["show_window"]()
    press = cmds.button.call_args_list[0].kwargs["command"]
    cmds.intFieldGrp.return_value = stream._server.port()
    press(False)

    maya = plugin["STREAM"]
    assert maya.client.status == (
        "Connected with 3 bones and 2 blendshape targets, without 1 which have the name of another"
    )
    assert maya.client.parents() == {"ns:hip": None, "ns:foot": None, "ns:knee": "ns:hip"}
    assert wait_until(lambda: is_posed(bones=bones, worlds=worlds))
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.25, "blink": 0.5})
    assert blendshape.amount_parameter("smile").is_driven()

    for dag_path in dag_paths.values():
        dag_path.isValid.return_value = False
    assert wait_until(lambda: not maya.client.is_connected())
    assert "gone" in maya.client.status
    plugin["uninitializePlugin"](None)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_maya_plugin_sends_whole_skeletons(monkeypatch):
    """
    A joint brings every joint of its skeleton and all that is above it, past a group
    between two joints, but not the meshes below it or another skeleton.

    """
    types_by_path = {
        "|rig": "transform",
        "|rig|hip": "joint",
        "|rig|hip|offset": "transform",
        "|rig|hip|offset|knee": "joint",
        "|rig|hip|offset|knee|prop": "transform",
        "|rig|hip|tail": "joint",
        "|geo": "transform",
        "|geo|body": "transform",
        "|other": "joint",
    }
    cmds = mock.MagicMock()
    cmds.nodeType.side_effect = types_by_path.get
    cmds.ls.return_value = []
    cmds.listRelatives.side_effect = lambda path, **kwargs: [
        below
        for below, kind in types_by_path.items()
        if below.startswith(f"{path}|") and kind == kwargs["type"]
    ]
    api = mock.MagicMock()
    api.MPxCommand = object
    monkeypatch.setitem(sys.modules, "maya", types.SimpleNamespace(cmds=cmds, mel=mock.MagicMock()))
    monkeypatch.setitem(
        sys.modules,
        "maya.api",
        types.SimpleNamespace(OpenMaya=api, OpenMayaAnim=mock.MagicMock()),
    )
    objects_to_send = runpy.run_path(build_dcc_plugins.PLUGINS[0])["objects_to_send"]

    skeleton = ["|rig", "|rig|hip", "|rig|hip|offset", "|rig|hip|offset|knee", "|rig|hip|tail"]
    assert objects_to_send(shapes=[], joints=["|rig|hip|offset|knee"]) == skeleton
    assert objects_to_send(shapes=["|geo|body|bodyShape"], joints=["|rig|hip|tail"]) == ["|geo", "|geo|body", *skeleton]
    assert objects_to_send(shapes=["|geo|body|bodyShape"], joints=[]) == ["|geo", "|geo|body"]


# ----------------------------------------------------------------------------------------------------------------------
class FakeMatrix(list):
    """
    Stands for a matrix of Blender, which is a list of rows.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def to_3x3(self):
        """
        Gives the part which turns and scales.

        Returns:
            What has a determinant.

        """
        return mock.Mock(**{"determinant.return_value": np.linalg.det(np.array(self)[:3, :3])})


# ----------------------------------------------------------------------------------------------------------------------
def test_the_blender_plugin(blendshape, stream, bones, monkeypatch):
    """
    The plugin sends the armature which is selected in Blender. The turn and the scale of
    0.01 which an imported file has on its armature do not end up on the bones. The shape
    keys of its meshes go with it, without the basis, and one which is muted counts as 0.

    """
    worlds = pose(turn=35.0)

    # -- In metres and with Z up, which the armature turns to what the bones are in
    up = np.array(stream_client.Z_UP_TO_Y_UP).reshape(4, 4)
    space = np.linalg.inv(up) @ np.diag([0.01, 0.01, 0.01, 1.0])
    pose_bones, previous = [], None
    for name in ("hip", "knee", "foot"):
        bone = types.SimpleNamespace(
            name=name,
            parent=previous,
            children=[],
            matrix=FakeMatrix(np.asarray(worlds[name]).tolist()),
        )
        if previous is not None:
            previous.children.append(bone)
        pose_bones.insert(0, bone)
        previous = bone
    armature = types.SimpleNamespace(
        name="rig",
        type="ARMATURE",
        pose=types.SimpleNamespace(bones=pose_bones),
        matrix_world=FakeMatrix(space.tolist()),
    )

    registered = []
    bpy = mock.MagicMock()
    bpy.types = types.SimpleNamespace(PropertyGroup=object, Operator=object, Panel=object, Scene=type("Scene", (), {}))
    bpy.app.version_string = "4.2.0"
    bpy.app.timers.register.side_effect = lambda function, persistent: registered.append(function)

    # -- As Blender does, by the object itself
    bpy.app.timers.is_registered.side_effect = lambda function: any(
        function is held
        for held in registered
    )
    bpy.app.timers.unregister.side_effect = registered.remove
    basis, smile, blink = (
        types.SimpleNamespace(name=name, value=0.5, mute=name == "blink")
        for name in ("Basis", "smile", "blink")
    )
    keys = types.SimpleNamespace(use_relative=True, reference_key=basis, key_blocks=[basis, smile, blink])

    def mesh_object(name, shape_keys, moved_by):
        """
        Stands for a mesh object of Blender.

        """
        return types.SimpleNamespace(
            name=name,
            type="MESH",
            data=types.SimpleNamespace(shape_keys=shape_keys),
            find_armature=lambda: moved_by,
        )

    bpy.data.objects = {
        "rig": armature,
        "body": mesh_object(name="body", shape_keys=keys, moved_by=armature),
        "hat": mesh_object(name="hat", shape_keys=None, moved_by=armature),
        "someone": mesh_object(name="someone", shape_keys=keys, moved_by=None),
    }
    monkeypatch.setitem(sys.modules, "bpy", bpy)

    plugin = runpy.run_path(build_dcc_plugins.PLUGINS[1])
    plugin["register"]()
    settings = types.SimpleNamespace(port=stream._server.port(), unit="m")
    context = types.SimpleNamespace(
        object=armature,
        scene=types.SimpleNamespace(skinned_alive_stream=settings),
    )
    panel = plugin["SKINNED_ALIVE_PT_stream"]()
    panel.layout = mock.MagicMock()
    panel.draw(context=context)
    assert plugin["SKINNED_ALIVE_OT_connect"]().execute(context=context) == {"FINISHED"}
    assert list(plugin["STREAM"].client.parents()) == ["hip", "knee", "foot"]
    assert registered[0]() == 1.0 / stream_client.RATE
    assert wait_until(lambda: is_posed(bones=bones, worlds=worlds))
    assert plugin["STREAM"]._targets == {"body": ["smile", "blink"]}
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.0})
    blink.mute = False
    keys.key_blocks.remove(smile)
    assert registered[0]() == 1.0 / stream_client.RATE
    assert wait_until(lambda: amounts_of(blendshape) == {"smile": 0.5, "blink": 0.5})
    panel.draw(context=context)

    # -- Another skeleton in the same armature is no longer what it connected with
    pose_bones[0].name = "toe"
    assert registered[0]() is None
    assert not plugin["STREAM"].client.is_connected()
    plugin["unregister"]()
    assert not registered
