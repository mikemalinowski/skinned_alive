"""
This should contain the base class and factory for the item types
"""
import os
import weakref

import factories
import signalling

from ..libraries.base import disable_unsupported
from ..parameters.base import parameter_factory
from ... import constants
from ... import preferences


# ----------------------------------------------------------------------------------------------------------------------
class ItemTypeFactory(factories.Factory):
    """
    The factory which finds every ItemTrait plugin, both in the plugins folder
    next to this file and in the folders given by the plugin environment
    variable. Use as_singular (or itemtype_factory) to get the shared instance.
    """

    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for ItemTrait plugins, identified by their
        identifier attribute.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=ItemTrait,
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
        When it is created, the preferences of every trait it found are
        declared.

        Returns:
            The ItemTypeFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class ItemTrait:
    """
    The base class for every trait. A trait adds data and behaviour to the item
    it is bound to, and emits changed when that data changes.
    """

    identifier = ""
    priority = 0

    # -- This allows a trait to require that other traits be
    # -- bound to it before it can bind to the item.
    required_traits = []

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries = []

    # -- The preferences this trait reads, as a list of Preference. See
    # -- skinned_alive.preferences.
    preferences: list = []

    # -- Tracker for traits to know their data version
    data_version = 1

    # -- Anywhere in the ui where a trait is represented, it will be visualised
    # -- with this icon
    icon = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, item):
        """
        Binds the trait to an item, which is held weakly.

        Args:
            item: The item this trait belongs to.

        """
        self._parameters = {}
        self._item_reference = weakref.ref(item)
        self.changed = signalling.WeakSignal()

    # ------------------------------------------------------------------------------------------------------------------
    def declare_parameter(self, label, parameter_type, default_value=None, readonly=None):
        """
        Creates a parameter on this trait, replacing any with the same label.

        Args:
            label: The name the parameter is looked up by.
            parameter_type: The identifier of the parameter type, such as
                "float" or "vector3".
            default_value: The starting value, or None for the default of the
                parameter type. Not used when readonly is given.
            readonly: A callable taking the time and returning the value, which
                makes the parameter read-only. When the value behind it
                changes, call notify_changed on the parameter.

        Returns:
            The new parameter.

        """
        new_parameter = parameter_factory().request(parameter_type)(
            value=default_value,
            readonly=readonly,
        )
        self._parameters[label] = new_parameter
        return new_parameter

    # ------------------------------------------------------------------------------------------------------------------
    def register_parameter(self, label, parameter):
        """
        Makes an existing parameter available under the given label, replacing
        any with the same label. This is for parameters which belong to
        something the trait holds, such as a layer, and so outlive any one
        label.

        Args:
            label: The name the parameter is looked up by.
            parameter: The parameter.

        """
        self._parameters[label] = parameter

    # ------------------------------------------------------------------------------------------------------------------
    def contextual_functions(self) -> list[dict]:
        """
        Gives the functions this trait offers in the right-click menu of its
        item. Each one is a dictionary with these keys:

            * "label": The text shown in the menu.
            * "callable": What to call when it is chosen, with no arguments.
            * "icon": Optional. The absolute path of a png or svg to show
              beside the label.

        The callables should be assumed to be triggered through UI mechanisms
        rather than programatical ones - so bear that in mind when
        implementing them.

        Returns:
            A list of dictionaries, which is empty if there is nothing to offer.

        """
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def parameter_labels(self) -> list[str]:
        """
        Returns the label of every parameter on this trait.

        Returns:
            A list of labels, in the order they were added.

        """
        return list(self._parameters)

    # ------------------------------------------------------------------------------------------------------------------
    def parameter(self, parameter_label):
        """
        Returns the parameter with the given label.

        Args:
            parameter_label: The label the parameter was declared with.

        Returns:
            The parameter, or None if this trait has none with that label.

        """
        return self._parameters.get(parameter_label, None)

    # ------------------------------------------------------------------------------------------------------------------
    def has_parameter(self, parameter_label):
        """
        Returns whether this trait has a parameter with the given label.

        Args:
            parameter_label: The label to look for.

        Returns:
            True if the parameter exists, False otherwise.

        """
        return parameter_label in self._parameters

    # ------------------------------------------------------------------------------------------------------------------
    def remove_parameter(self, parameter_label):
        """
        Removes the parameter with the given label from this trait.

        Args:
            parameter_label: The label of the parameter to remove, which must
                exist.

        """
        del self._parameters[parameter_label]

    # ------------------------------------------------------------------------------------------------------------------
    def item(self):
        """
        Returns the item this trait belongs to.

        Returns:
            The item, or None if it has been garbage collected.

        """
        return self._item_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        This function is expected to serialise everything about this trait into a json
        serialisable dictionary.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {}

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        This is expected to update the state of this trait based on the data
        provided. When a file is loaded, every item in it exists before any trait
        is deserialised.

        Items are referred to by guid. A guid is looked up in the whole scene, so a
        guid which was not in the file may still find an item which was already
        in the scene, and that link is made. A guid which finds nothing is for the
        trait to deal with, as only the trait knows what the reference means:

            * If it can carry on without it, return a warning describing what
              was left out.
            * If it cannot, raise. The whole load is then rolled back.

        Args:
            data: A dictionary given by serialise.

        Returns:
            A list of warnings for the user, which is empty if there are none.

        """
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self):
        """
        This allows a developer to return a Qt widget to represent options, details, parameters
        or information about this trait.

        Returns:
            The widget, or None when the trait has no ui.

        """
        return None


# ----------------------------------------------------------------------------------------------------------------------
def trait_factory():
    """
    Returns the shared factory of item traits.

    Returns:
        The ItemTypeFactory instance.

    """
    return ItemTypeFactory.as_singular()
