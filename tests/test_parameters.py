"""
Tests for parameters: type checking, driving one parameter from another, and
the signals emitted when values and connections change.
"""
import pytest

import skinned_alive

from skinned_alive.extensions.parameters.base import parameter_factory


# ----------------------------------------------------------------------------------------------------------------------
def make(identifier, value=None):
    """
    Creates a parameter of the given type through the factory.

    Args:
        identifier: The parameter type, such as "float".
        value: The starting value, or None for the type's default.

    Returns:
        The new parameter.

    """
    return parameter_factory().request(identifier)(value=value)


# ----------------------------------------------------------------------------------------------------------------------
def count_emits(signal):
    """
    Connects a counter to a signal.

    Args:
        signal: The signal to count.

    Returns:
        A list which gains an entry each time the signal is emitted.

    """
    calls = []

    def on_emit(*args):
        """
        Records the arguments of one emit.

        Args:
            *args: The arguments the signal emitted.

        """
        calls.append(args)

    # -- Keep the callback alive, in case the signal only holds it weakly
    _CALLBACKS.append(on_emit)
    signal.connect(on_emit)
    return calls


_CALLBACKS = []


# ----------------------------------------------------------------------------------------------------------------------
def test_default_value_comes_from_type():
    """
    A parameter given no value starts with its type's default.

    """
    assert make("str").get() == ""
    assert make("int").get() == 0


# ----------------------------------------------------------------------------------------------------------------------
def test_type_checking():
    """
    Values of the wrong type are refused, including bools for ints, and
    floats accept ints.

    """
    with pytest.raises(TypeError):
        make("str", value=3)

    with pytest.raises(TypeError):
        make("int", value=True)

    parameter = make("float", value=1)
    assert parameter.get() == 1.0
    assert isinstance(parameter.get(), float)


# ----------------------------------------------------------------------------------------------------------------------
def test_driven_value_and_notification_down_a_chain():
    """
    Setting the start of a chain changes, and notifies, every parameter
    down it.

    """
    a = make("float", value=1.0)
    b = make("float")
    c = make("float")

    assert a.connect(connect_to=b)
    assert b.connect(connect_to=c)

    c_changes = count_emits(signal=c.changed)
    a.set(value=5.0)

    assert c.get() == 5.0
    assert len(c_changes) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_setting_a_driven_parameter_raises():
    """
    A driven parameter cannot be set, as its own value would never show.

    """
    a = make("float")
    b = make("float")
    a.connect(connect_to=b)

    with pytest.raises(RuntimeError):
        b.set(value=2.0)


# ----------------------------------------------------------------------------------------------------------------------
def test_cycles_and_bad_types_are_refused():
    """
    Connections which would loop, connect to self or mix types are refused.

    """
    a = make("float")
    b = make("float")
    c = make("float")
    a.connect(connect_to=b)
    b.connect(connect_to=c)

    assert not c.connect(connect_to=a)
    assert not a.connect(connect_to=a)
    assert not make("bool").connect(connect_to=make("int"))
    assert not make("int").connect(connect_to=make("float"))


# ----------------------------------------------------------------------------------------------------------------------
def test_force_connect_takes_over_from_previous_driver():
    """
    Forcing a connection removes the driven parameter from its old driver.

    """
    a = make("float", value=1.0)
    b = make("float", value=2.0)
    c = make("float")
    a.connect(connect_to=c)

    assert not b.connect(connect_to=c)
    assert b.connect(connect_to=c, force=True)

    assert c.get() == 2.0
    assert a.driven_parameters() == []
    assert b.driven_parameters() == [c]


# ----------------------------------------------------------------------------------------------------------------------
def test_disconnect():
    """
    Disconnecting one or all driven parameters leaves the driver's own
    driver in place and gives each disconnected parameter its own value back.

    """
    source = make("float", value=9.0)
    a = make("float", value=1.0)
    b = make("float", value=2.0)
    c = make("float", value=3.0)
    source.connect(connect_to=a)
    a.connect(connect_to=b)
    a.connect(connect_to=c)

    b_changes = count_emits(signal=b.changed)
    a.disconnect(other=b)

    assert b.get() == 2.0
    assert len(b_changes) == 1
    assert a.driven_parameters() == [c]
    assert a.driving_parameter() is source

    a.disconnect()
    assert c.get() == 3.0
    assert a.driven_parameters() == []
    assert a.driving_parameter() is source

    a.disconnect_driver()
    assert not a.is_driven()
    assert source.driven_parameters() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_item_does_not_forward_trait_base_methods():
    """
    Methods every trait has, such as parameter, cannot be called through the
    item, while methods of a single trait still can.

    """
    scene = skinned_alive.Scene()
    with skinned_alive.undo_suspended():
        bone = scene.add_item("bone")

    with pytest.raises(AttributeError):
        bone.parameter("name")

    with pytest.raises(AttributeError):
        bone.serialise()

    assert bone.trait("default").parameter("name") is not None
    assert bone.name() == bone.trait("default").name()
    skinned_alive.undo_stack().clear()


# ----------------------------------------------------------------------------------------------------------------------
class _Source:
    """
    Stands in for a trait which owns a read-only parameter.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with a value of 1.0 and no times asked for.

        """
        self.value = 1.0
        self.times = []

    # ------------------------------------------------------------------------------------------------------------------
    def read(self, time):
        """
        Returns the value, recording the time it was asked for.

        Args:
            time: The time the value is read at.

        Returns:
            The value.

        """
        self.times.append(time)
        return self.value


# ----------------------------------------------------------------------------------------------------------------------
def test_read_only_parameter_reads_from_its_callable_with_time():
    """
    A parameter given a readonly callable is read-only, returns what it gives
    and passes the time through, including through a parameter it drives.

    """
    source = _Source()
    parameter = parameter_factory().request("float")(readonly=source.read)
    driven = make("float")

    assert parameter.readonly
    assert not driven.readonly
    assert parameter.get(time=5) == 1.0

    parameter.connect(connect_to=driven)
    source.value = 2.0
    assert driven.get(time=7) == 2.0
    assert source.times == [5, 7]


# ----------------------------------------------------------------------------------------------------------------------
def test_read_only_parameter_cannot_be_set_or_driven():
    """
    Setting or driving a read-only parameter raises, and can_connect says
    no to it.

    """
    source = _Source()
    parameter = parameter_factory().request("float")(readonly=source.read)
    driver = make("float")

    with pytest.raises(RuntimeError):
        parameter.set(value=3.0)

    assert not driver.can_connect(connect_to=parameter)
    with pytest.raises(RuntimeError):
        driver.connect(connect_to=parameter)


# ----------------------------------------------------------------------------------------------------------------------
def test_notify_changed_reaches_driven_parameters():
    """
    The owner calling notify_changed tells everything downstream.

    """
    source = _Source()
    parameter = parameter_factory().request("float")(readonly=source.read)
    driven = make("float")
    parameter.connect(connect_to=driven)

    driven_changes = count_emits(signal=driven.changed)
    parameter.notify_changed()

    assert len(driven_changes) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_read_only_parameter_does_not_keep_its_owner_alive():
    """
    A bound method given as readonly is held weakly, so once its owner is gone the
    parameter gives None.

    """
    source = _Source()
    parameter = parameter_factory().request("float")(readonly=source.read)

    del source
    assert parameter.get() is None
