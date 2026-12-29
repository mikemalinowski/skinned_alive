"""
Transform stack trait, which drives the transform layers of a whole scene.

The stack is its own item, and a scene can have only one. Every transform in
the scene is given the same layers in the same order, with the same alphas and
the same active layer. Transforms which are added to the scene later are brought
in step when they arrive.

The matrices belong to the transforms. The stack only knows which layers there
are, and holds an alpha parameter for each, labelled layer.<name>.alpha, which
drives the alpha of that layer on every transform. Driving the stack's alpha
therefore fades the layer across the whole scene.

A transform can also have layers of its own, which stay above the layers of the
stack and are left alone. A transform which leaves the scene keeps its layers
as they are.
"""
from collections.abc import Mapping, Sequence
from typing import Any

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.extensions.traits.base import trait_factory
from skinned_alive.lib import Matrix4, Vector3


# ----------------------------------------------------------------------------------------------------------------------
class TransformStackTrait(skinned_alive.ItemTrait):
    """
    Holds the layers, alphas and active layer for a whole scene, and keeps
    every transform in that scene in step with them.
    """
    identifier = 'transform_stack'
    icon = resources.icon("stack")

    required_traits = [
        "hierarchical",
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Sets up an empty stack and starts listening for items joining the
        scene. Raises a ValueError if the scene already has a stack.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(TransformStackTrait, self).__init__(*args, **kwargs)
        self.item().trait(constants.DEFAULT_TRAIT).set_never_draw()

        # -- {layer_name: alpha parameter}, lowest layer first. The base layer
        # -- is not in here, as it belongs to each transform and is always there.
        self._alphas: dict[str, skinned_alive.Parameter] = {}
        self._active_layer: str | None = None

        # -- The scene this stack drives, which is the one its item was made in
        self._scene: skinned_alive.Scene = self.item().scene()
        self._validate_scene()

        # -- The scene tells us when an item has joined it, including this
        # -- stack's own item once all of its traits are bound
        self._scene.item_added.connect(self._on_item_added)

    # -- Scene
    # ------------------------------------------------------------------------------------------------------------------
    def scene(self) -> skinned_alive.Scene:
        """
        Returns the scene this stack drives.

        Returns:
            The scene.

        """
        return self._scene

    # ------------------------------------------------------------------------------------------------------------------
    def transforms(self) -> list[skinned_alive.Item]:
        """
        Returns every item in the scene which has a transform.

        Returns:
            The items with a transform trait, or an empty list when this stack
            has been removed from its scene.

        """
        if not self._in_scene():
            return []
        return self._scene.items_with_traits("transform")

    # -- Layers
    # ------------------------------------------------------------------------------------------------------------------
    def layers(self) -> list[str]:
        """
        Returns the name of every layer, lowest first. The base layer is not
        included.

        Returns:
            The layer names, lowest first.

        """
        return list(self._alphas)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add transform layer")
    def add_layer(self, layer_name: str) -> None:
        """
        Adds a layer to every transform in the scene, above the other layers of
        the stack. A transform which already has a layer with this name keeps
        its matrix.

        Args:
            layer_name: The name of the new layer.

        """
        if layer_name == self._base_layer() or layer_name in self._alphas:
            raise ValueError(f"There is already a transform layer called {layer_name!r}")

        self._set_alphas({**self._alphas, layer_name: self._create_alpha(alpha=1.0)})
        self._sync_all()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove transform layer")
    def remove_layer(self, layer_name: str) -> None:
        """
        Removes a layer from every transform in the scene, along with the
        matrices which are on it.

        Args:
            layer_name: The name of the layer to remove.

        """
        self._validate_layer(layer_name=layer_name)

        # -- Take the layer out of the stack, and stop it being the active layer
        self._set_alphas(
            {
                name: alpha
                for name, alpha in self._alphas.items()
                if name != layer_name
            },
        )
        if self._active_layer == layer_name:
            self._set_active(None)

        # -- Each transform puts its own matrices back on undo
        for transform in self.transforms():
            if transform.has_layer(layer_name):
                transform.remove_layer(layer_name)
        self._sync_all()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Rename transform layer")
    def rename_layer(self, layer_name: str, new_name: str) -> None:
        """
        Renames a layer on every transform in the scene. It keeps its matrices,
        its place, its alpha and whether it is active.

        Raises a ValueError, changing nothing, when the new name is empty or is
        taken. A transform may have a layer of its own with that name, which
        counts too, as the two would become one.

        Args:
            layer_name: The name of the layer.
            new_name: The new name.

        """
        self._validate_layer(layer_name=layer_name)
        if new_name == layer_name:
            return

        if not new_name:
            raise ValueError("A transform layer must have a name")

        if new_name == self._base_layer() or new_name in self._alphas:
            raise ValueError(f"There is already a transform layer called {new_name!r}")

        # -- Check every transform before changing any of them
        transforms = self.transforms()
        for transform in transforms:
            if transform.has_layer(new_name):
                raise ValueError(f"{transform} already has a layer of its own called {new_name!r}")

        # -- Renamed rather than removed and added, so the values and the
        # -- connections of each layer stay as they are
        for transform in transforms:
            if transform.has_layer(layer_name):
                transform.rename_layer(layer_name, new_name)

        was_active = self._active_layer == layer_name
        self._set_alphas(
            {
                new_name if name == layer_name else name: alpha
                for name, alpha in self._alphas.items()
            },
        )
        if was_active:
            self._set_active(new_name)
        self._sync_all()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Move transform layer")
    def set_layer_index(self, layer_name: str, idx: int) -> None:
        """
        Moves a layer, where 0 is the lowest and sits directly above the base
        layer.

        Args:
            layer_name: The name of the layer to move.
            idx: The index to move it to.

        """
        self._validate_layer(layer_name=layer_name)
        if not 0 <= idx < len(self._alphas):
            raise IndexError(f"Layer index {idx} is out of range")

        # -- Rebuild the alphas in the new order, as the dict order is the
        # -- layer order
        names = self.layers()
        names.remove(layer_name)
        names.insert(idx, layer_name)
        self._set_alphas(
            {
                name: self._alphas[name]
                for name in names
            },
        )
        self._sync_all()

    # ------------------------------------------------------------------------------------------------------------------
    def get_layer_alpha(self, layer_name: str) -> float:
        """
        Returns how much of a layer is used, from 0.0 to 1.0.

        Args:
            layer_name: The name of the layer.

        Returns:
            The alpha of the layer.

        """
        self._validate_layer(layer_name=layer_name)
        return self._alphas[layer_name].get()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set transform layer alpha")
    def set_layer_alpha(self, layer_name: str, alpha: float) -> None:
        """
        Sets how much of a layer is used by every transform in the scene, from
        0.0 to 1.0. The transforms follow through their connection to the
        stack's alpha parameter.

        Args:
            layer_name: The name of the layer.
            alpha: The alpha, from 0.0 to 1.0.

        """
        self._validate_layer(layer_name=layer_name)
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"An alpha must be from 0.0 to 1.0, got {alpha}")

        self._alphas[layer_name].set(alpha)

    # ------------------------------------------------------------------------------------------------------------------
    def active_layer(self) -> str | None:
        """
        Returns the name of the active layer, or None if there is not one.

        Returns:
            The active layer name, or None.

        """
        return self._active_layer

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set active transform layer")
    def set_active_layer(self, layer_name: str | None) -> None:
        """
        Sets the layer which every transform in the scene uses when it is not
        given a layer name. Use None to go back to the base layer.

        Args:
            layer_name: The name of the layer, or None for the base layer.

        """
        if layer_name is not None and layer_name != self._base_layer():
            self._validate_layer(layer_name=layer_name)

        self._set_active(layer_name)
        self._sync_all()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Reset transforms")
    def reset_layer(self, layer_name: str) -> list[skinned_alive.Item]:
        """
        Puts every transform in the scene back to the identity on one layer, so
        that the layer changes nothing. The base layer can not be reset, as it
        holds the bind pose. A value which another parameter drives is left to
        its driver.

        Args:
            layer_name: The name of the layer to reset.

        Returns:
            The items with a value which is driven, so was left as it is.

        """
        self._validate_layer(layer_name=layer_name)

        driven = []
        for transform in self.transforms():
            if not transform.has_layer(layer_name):
                continue

            is_driven = False
            for label, value in (
                ("position", Vector3()),
                ("rotation", Vector3()),
                ("scale", Vector3(1.0, 1.0, 1.0)),
            ):
                parameter = transform.trait("transform").parameter(f"layer.{layer_name}.{label}")
                if parameter.is_driven():
                    is_driven = True
                else:
                    parameter.set(value)
            if is_driven:
                driven.append(transform)
        return driven

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set transforms on layer")
    def set_transforms_on_layer(
        self,
        layer_name: str,
        transforms: Mapping[str, Matrix4 | Sequence[Sequence[float]] | Sequence[float]],
    ) -> list[str]:
        """
        Sets the matrices of many items on one layer, from {item_name: matrix}.
        Returns the names which are not in the scene, those are skipped.

        Args:
            layer_name: The name of the layer to set the matrices on.
            transforms: The matrices to set, keyed by item name.

        Returns:
            The item names which are not in the scene.

        """
        if layer_name != self._base_layer():
            self._validate_layer(layer_name=layer_name)

        by_name = {
            transform.name(): transform
            for transform in self.transforms()
        }

        # -- Check every matrix first, so that a bad one changes nothing
        matrices = {
            name: Matrix4(matrix)
            for name, matrix in transforms.items()
            if name in by_name
        }
        for name, matrix in matrices.items():
            by_name[name].set_matrix(matrix, layer_name)

        return [
            name
            for name in transforms
            if name not in by_name
        ]

    # -- The changes to the stack itself. The transforms record their own.
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set transform layers")
    def _set_alphas(self, alphas: dict[str, skinned_alive.Parameter]) -> None:
        """
        Replaces the layers and their alpha parameters, as one undoable step.
        The parameters themselves are kept, so their connections are too.

        Args:
            alphas: {layer_name: alpha parameter}, lowest layer first.

        Returns:
            None for the caller, and the previous alphas as the undo data.

        """
        # -- Dicts with the same items in a different order are equal, but
        # -- the order of the layers matters
        if list(alphas.items()) == list(self._alphas.items()):
            return None, skinned_alive.IgnoreUndo

        original_alphas = self._alphas
        self._alphas = alphas
        self._register_alpha_parameters()
        self.changed.emit()
        return None, original_alphas

    # ------------------------------------------------------------------------------------------------------------------
    @_set_alphas.undoer
    def _undo_set_alphas(
        self,
        alphas: dict[str, skinned_alive.Parameter],
        undo_data: dict[str, skinned_alive.Parameter],
    ) -> None:
        """
        Puts back the alphas from before _set_alphas.

        Args:
            alphas: The alphas _set_alphas was given.
            undo_data: The alphas from before.

        """
        self._alphas = undo_data
        self._register_alpha_parameters()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set active transform layer")
    def _set_active(self, layer_name: str | None) -> None:
        """
        Sets the active layer of the stack, as one undoable step.

        Args:
            layer_name: The name of the layer, or None for the base layer.

        Returns:
            None for the caller, and the previous active layer as the undo data.

        """
        if layer_name == self._active_layer:
            return None, skinned_alive.IgnoreUndo

        original_layer_name = self._active_layer
        self._active_layer = layer_name
        self.changed.emit()
        return None, original_layer_name

    # ------------------------------------------------------------------------------------------------------------------
    @_set_active.undoer
    def _undo_set_active(self, layer_name: str | None, undo_data: str | None) -> None:
        """
        Puts back the active layer from before _set_active.

        Args:
            layer_name: The layer name _set_active was given.
            undo_data: The active layer from before.

        """
        self._active_layer = undo_data
        self.changed.emit()

    # -- Keeping the transforms in step
    # ------------------------------------------------------------------------------------------------------------------
    def _sync_all(self) -> None:
        """
        Brings every transform in the scene in step with this stack.

        """
        for transform in self.transforms():
            self._sync_layers(transform=transform)
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _sync_layers(self, transform: skinned_alive.Item) -> None:
        """
        Gives a transform the layers of this stack. Anything which already
        matches is left alone, so this is cheap to repeat.

        Args:
            transform: The item with a transform to bring in step.

        """
        # -- Make sure the transform has every layer, with its alpha driven by
        # -- the stack's. Connections are not undoable, but they belong to the
        # -- parameters, which an undo keeps, so they need no undoing.
        for layer_name, alpha in self._alphas.items():
            if not transform.has_layer(layer_name):
                transform.add_layer(layer_name)

            target = transform.trait("transform").parameter(f"layer.{layer_name}.alpha")
            if target.driving_parameter() is not alpha:
                alpha.connect(
                    connect_to=target,
                    force=True,
                )

        # -- Then match the order and the active layer
        transform.set_layer_order(self.layers())
        transform.set_active_layer(self._active_layer)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_item_added(self, item: skinned_alive.Item) -> None:
        """
        Brings anything added to the scene in step. When the item is this
        stack itself, which is also the case when an undo brings it back, the
        whole scene is synced.

        Args:
            item: The item which was added to the scene.

        """
        # -- A stack which has been removed from the scene drives nothing
        if not self._in_scene():
            return

        # -- Adding an item to a scene is not undoable, so neither is bringing
        # -- it in step as it arrives
        with skinned_alive.undo_suspended():
            if item is self.item():
                self._sync_all()
                return

            # -- Only look at what was added, as going through the whole scene
            # -- each time would make building a large scene very slow
            if item.has_trait("transform"):
                self._sync_layers(transform=item)

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_alpha(self, alpha: float) -> skinned_alive.Parameter:
        """
        Creates the alpha parameter of a layer, which emits changed on this
        stack when it changes.

        Args:
            alpha: The starting alpha.

        Returns:
            The new parameter.

        """
        parameter = parameter_factory().request("float")(value=alpha)
        parameter.changed.connect(self._on_alpha_changed)
        return parameter

    # ------------------------------------------------------------------------------------------------------------------
    def _on_alpha_changed(self, *args: Any) -> None:
        """
        Emits changed when the alpha of a layer changes, whether it was set or
        the parameter driving it changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _register_alpha_parameters(self) -> None:
        """
        Makes the alpha parameter of each current layer available on this
        trait as layer.<name>.alpha, taking away those of removed layers.

        """
        for label in self.parameter_labels():
            if label.startswith("layer."):
                self.remove_parameter(label)

        for layer_name, alpha in self._alphas.items():
            self.register_parameter(f"layer.{layer_name}.alpha", alpha)

    # ------------------------------------------------------------------------------------------------------------------
    def _in_scene(self) -> bool:
        """
        Returns True if this stack's item is still in its scene.

        """
        return self._scene.find_item(self.item().guid()) is self.item()

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_scene(self) -> None:
        """
        Raises a ValueError if the scene already has a transform stack.

        """
        if any(
            item is not self.item()
            for item in self._scene.items_with_traits("transform_stack")
        ):
            raise ValueError("A scene can only have one transform stack")

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_layer(self, layer_name: str) -> None:
        """
        Raises a KeyError if the stack has no layer with the given name.

        Args:
            layer_name: The name of the layer.

        """
        if layer_name not in self._alphas:
            raise KeyError(f"The transform stack has no layer called {layer_name!r}")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _base_layer() -> str:
        """
        Returns the name of the base layer, which every transform always has.

        Returns:
            The base layer name.

        """
        return trait_factory().request("transform").base_layer

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        This function is expected to serialise everything about this trait into a json
        serialisable dictionary.

        Returns:
            A dictionary which can be saved as JSON.

        """
        # -- A list, as the order of a dictionary is not kept in a file
        return {
            "layers": [
                {
                    "name": layer_name,
                    "alpha": alpha.get(),
                }
                for layer_name, alpha in self._alphas.items()
            ],
            "active_layer": self._active_layer,
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        This is expected to update the state of this trait based on the data
        provided.

        Args:
            data: A dictionary given by serialise.

        Returns:
            An empty list, as nothing here can be left out.

        """
        self._alphas = {
            entry["name"]: self._create_alpha(alpha=float(entry["alpha"]))
            for entry in data["layers"]
        }
        self._register_alpha_parameters()
        self._active_layer = data["active_layer"]

        # -- Connect the alphas to the transforms, which are all in the scene
        # -- by now. Loading is not part of the history.
        with skinned_alive.undo_suspended():
            for transform in self.transforms():
                self._sync_layers(transform=transform)

        return []
