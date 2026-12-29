import os
import weakref

import factories
import signalling
import undostack

from ... import preferences
from ... import constants
from ..libraries.base import disable_unsupported

# -- The same history skinned_alive.core.history records onto. It is fetched by
# -- name, as importing history here would be circular: history imports the
# -- traits, which import this.
_undo_stack = undostack.get_stack("skinned_alive")


# ----------------------------------------------------------------------------------------------------------------------
def _same(first, second) -> bool:
    """
    Returns whether two values are equal, treating values which cannot be
    compared as different.

    Args:
        first: The first value.
        second: The second value.

    Returns:
        True if they are equal, False otherwise.

    """
    try:
        return bool(first == second)

    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------------------------------------------------------
class Parameter:
    """
    A single typed value which a trait exposes. A parameter can be driven by
    another parameter of a compatible type, in which case its value is read
    from the driver rather than from its own stored value.

    A parameter given a readonly callable is read-only: its value always
    comes from calling it, and it can neither be set nor driven, though it can
    drive other parameters. The trait which owns it calls notify_changed when
    the value behind the callable changes.
    """

    identifier = ""
    of_type = None

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries = []

    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, value=None, readonly=None):
        """
        Creates the parameter holding the given value, or reading its value
        from the readonly callable.

        Args:
            value: The starting value. When None, the default of the type is
                used, which is of_type called with no arguments. Not used
                when readonly is given.
            readonly: A callable taking the time and returning the value, which
                makes the parameter read-only. A bound method is held weakly,
                so the parameter does not keep its trait alive.

        """
        self._readonly = None
        self._value = None

        if readonly is not None:
            # -- Bound methods are held weakly, as the trait owning this
            # -- parameter is usually the one giving the callable
            if hasattr(readonly, "__self__"):
                self._readonly = weakref.WeakMethod(readonly)

            else:
                self._readonly = lambda: readonly

        else:
            if value is None:
                value = self.of_type()
            self._value = self.validate(value=value)

        self._source_connection = None
        self._destination_connections = []

        self.changed = signalling.Signal()
        self.connection_changed = signalling.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def validate(self, value):
        """
        Checks that the value can be held by this parameter. Parameter types
        which accept more than of_type, or less, override this.

        Args:
            value: The value to check.

        Returns:
            The value to store, which plugins may convert from what was given.

        """
        if not isinstance(value, self.of_type):
            raise TypeError(f"{type(self).__name__} needs a {self.of_type.__name__}, not a {type(value).__name__}")

        return value

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def accepts_type(cls, of_type) -> bool:
        """
        Returns whether a parameter holding values of the given type may
        drive this one. Parameter types which validate differently override
        this to match.

        Args:
            of_type: The type held by the would-be driver.

        Returns:
            True if it may drive this parameter, False otherwise.

        """
        return issubclass(of_type, cls.of_type)

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def readonly(self) -> bool:
        """
        Returns whether the parameter is read-only, which is when its value
        comes from a readonly callable.

        Returns:
            True if read-only, False otherwise.

        """
        return self._readonly is not None

    # ------------------------------------------------------------------------------------------------------------------
    def get(self, time: int = None):
        """
        Returns the value of the parameter. A read-only parameter calls its
        readonly callable, a driven one asks its driver, and any other gives its own
        stored value.

        Args:
            time: The time to read the value at.

        Returns:
            The value, or None if the readonly callable belonged to a trait
            which has been garbage collected.

        """
        if self._readonly is not None:
            readonly = self._readonly()
            if readonly is None:
                return None
            return readonly(time)

        driver = self.driving_parameter()
        if driver is not None:
            return driver.get(time=time)

        return self._value

    # ------------------------------------------------------------------------------------------------------------------
    @_undo_stack.undoable(label="Set parameter")
    def set(self, value):
        """
        Stores a new value and tells this parameter and everything it drives
        that the value has changed. This is undoable.

        Args:
            value: The new value.

        Returns:
            A pair of None for the caller and the previous value as the undo
            data, or IgnoreUndo when the value is unchanged.

        """
        if self.readonly:
            raise RuntimeError(f"{type(self).__name__} is read-only, so it cannot be set")

        # -- A driven parameter never shows its own value, so setting it
        # -- would be silently lost
        if self.is_driven():
            raise RuntimeError(f"{type(self).__name__} is driven by another parameter, so it cannot be set")

        value = self.validate(value=value)
        if _same(first=value, second=self._value):
            return None, undostack.Ignore

        original_value = self._value
        self._value = value
        self.notify_changed()
        return None, original_value

    # ------------------------------------------------------------------------------------------------------------------
    @set.undoer
    def _undo_set(self, value, undo_data):
        """
        Puts back the value which set replaced.

        Args:
            value: The value which was set.
            undo_data: The previous value.

        """
        self._value = undo_data
        self.notify_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def notify_changed(self):
        """
        Emits changed on this parameter and on every parameter downstream of
        it, as all of their values have changed. Connect refuses cycles, so
        this always ends.

        Set calls this itself. The trait owning a read-only parameter calls it
        when the value behind its readonly callable changes.

        """
        self.changed.emit()

        for parameter in self.driven_parameters():
            parameter.notify_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def can_connect(self, connect_to: "Parameter", force: bool = False) -> bool:
        """
        Checks whether this parameter can drive the given one.

        Args:
            connect_to: The parameter which would be driven.
            force: When True, a parameter which is already driven may be
                taken over.

        Returns:
            True if the connection can be made, False otherwise.

        """
        if connect_to is self:
            return False

        # -- A read-only parameter's value always comes from its readonly callable
        if connect_to.readonly:
            return False

        # -- The driver's values must be acceptable to the driven parameter
        if not connect_to.accepts_type(of_type=self.of_type):
            return False

        if connect_to.is_driven() and not force:
            return False

        # -- Walk up our own drivers. If the parameter we are about to drive
        # -- is among them, connecting would make a cycle
        driver = self.driving_parameter()
        while driver is not None:
            if driver is connect_to:
                return False
            driver = driver.driving_parameter()

        return True

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self, connect_to: "Parameter", force: bool = False) -> bool:
        """
        Makes this parameter drive the given one.

        Args:
            connect_to: The parameter to drive.
            force: When True, a parameter which is already driven is taken
                over from its current driver.

        Returns:
            True if the connection was made, False otherwise.

        Raises:
            RuntimeError: If the parameter to drive is read-only.

        """
        if connect_to.readonly:
            raise RuntimeError(f"{type(connect_to).__name__} is read-only, so it cannot be driven")

        if not self.can_connect(connect_to=connect_to, force=force):
            return False

        # -- Take the parameter away from its previous driver, so that
        # -- driver no longer lists it
        previous_driver = connect_to.driving_parameter()
        if previous_driver is not None:
            previous_driver.disconnect(other=connect_to)

        connect_to._source_connection = weakref.ref(self)
        self._destination_connections.append(weakref.ref(connect_to))
        self._prune_connections()

        # -- Both ends have a new connection, and the driven value now
        # -- comes from here
        self.connection_changed.emit()
        connect_to.connection_changed.emit()
        connect_to.notify_changed()

        return True

    # ------------------------------------------------------------------------------------------------------------------
    def disconnect(self, other: "Parameter | None" = None):
        """
        Stops this parameter driving the given one, or every parameter it
        drives when none is given. Each one goes back to its own value.

        Args:
            other: The driven parameter to disconnect, or None for all.

        """
        if other is None:
            targets = self.driven_parameters()

        elif other.driving_parameter() is self:
            targets = [other]

        else:
            return

        for target in targets:
            target._source_connection = None

        # -- Keep only the connections which are alive and were not removed
        self._destination_connections = [
            connection
            for connection in self._destination_connections
            if connection() is not None and connection() not in targets
        ]

        if not targets:
            return

        self.connection_changed.emit()

        for target in targets:
            target.connection_changed.emit()
            target.notify_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def disconnect_driver(self):
        """
        Stops whatever is driving this parameter from driving it.

        """
        driver = self.driving_parameter()
        if driver is not None:
            driver.disconnect(other=self)

    # ------------------------------------------------------------------------------------------------------------------
    def _prune_connections(self):
        """
        Drops connections to parameters which have been garbage collected.

        """
        self._destination_connections = [
            connection
            for connection in self._destination_connections
            if connection() is not None
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def is_driven(self) -> bool:
        """
        Returns whether another parameter drives this one.

        Returns:
            True if driven, False otherwise.

        """
        return self.driving_parameter() is not None

    # ------------------------------------------------------------------------------------------------------------------
    def driving_parameter(self) -> "Parameter | None":
        """
        Returns the parameter driving this one.

        Returns:
            The driving parameter, or None if there is none or it has been
            garbage collected.

        """
        if self._source_connection is None:
            return None

        return self._source_connection()

    # ------------------------------------------------------------------------------------------------------------------
    def driven_parameters(self) -> list["Parameter"]:
        """
        Returns the parameters this one drives which are still alive.

        Returns:
            A list of parameters.

        """
        return [
            connection()
            for connection in self._destination_connections
            if connection() is not None
        ]


# ----------------------------------------------------------------------------------------------------------------------
class ParameterFactory(factories.Factory):
    """
    The factory which finds every Parameter plugin, both in the plugins
    folder next to this file and in the folders given by the plugin
    environment variable. Use as_singular (or parameter_factory) to get
    the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for Parameter plugins, identified by
        their identifier attribute. When two share an identifier, the one with
        the highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Parameter,
            plugin_identifier="identifier",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "plugins",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls):
        """
        Returns the shared factory, creating it the first time this is called.
        When it is created, the preferences of every parameter type it found
        are declared.

        Returns:
            The ParameterFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
def parameter_factory():
    """
    Returns the shared factory of parameter types.

    Returns:
        The ParameterFactory instance.

    """
    return ParameterFactory.as_singular()
