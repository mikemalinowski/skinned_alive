"""
Transform trait, giving an item a position relative to its parent, made from a
stack of layers.

    * Each layer has a name, a position, an euler rotation, a scale, a rotation
      order and an alpha.
    * The first layer is always the base layer, which is relative to the parent.
    * Every other layer is relative to the layer directly below it.
    * World = ParentWorld * Base * Layer1 * Layer2 ...

Methods which read or change a layer take an optional layer_name. When it is not
given they use the active layer, or the base layer if no layer is active.

The values of every layer are parameters, so other items can read them and
drive them. The base layer's are under plain labels and every other layer's
are under layer.<name>.<value>:

    position, rotation, scale           settable, Vector3 (rotation is euler
                                        degrees, given as [x, y, z])
    rotation_order                      settable, one of ROTATION_ORDERS
    layer.<name>.alpha                  settable, float (the base layer has none)
    matrix, rotation_quaternion         read-only, made from the values above
    local_matrix, world_matrix          read-only, every layer combined

A layer's parameters belong to the layer, so they keep their connections
through an undo which removes and then restores the layer.

Matrices, positions and rotations are the value types from
skinned_alive.lib: Matrix4, Vector3 and Quaternion. They never change once made,
so they are stored and returned as they are, with no copying. Methods which
take one also take a list or tuple. See skinned_alive.lib.transformation for the
conventions: row-major, column vectors, euler degrees and [x, y, z, w]
quaternions.
"""
import logging
from collections.abc import Sequence
from typing import Any

import signalling

import skinned_alive
from skinned_alive import resources
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.lib import Matrix3, Matrix4, Quaternion, Vector3
from skinned_alive.lib.transformation import ROTATION_ORDERS

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
class TransformLayer:
    """
    One entry in the layers of a transform. Its values are held in
    parameters, and its matrix is made from them when asked for.
    """

    # -- The parameters which hold the values of the layer
    settable = (
        "position",
        "rotation",
        "scale",
        "rotation_order",
        "alpha",
    )

    # -- The parameters which are made from the settable ones
    readonly = (
        "matrix",
        "rotation_quaternion",
    )

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, name: str) -> None:
        """
        Creates the layer at the identity, fully used (an alpha of 1.0).

        Args:
            name: The name of the layer, unique within its transform.

        """
        self.name = name

        factory = parameter_factory()
        self.parameters = {
            "position": factory.request("vector3")(value=Vector3()),
            "rotation": factory.request("vector3")(value=Vector3()),
            "scale": factory.request("vector3")(value=Vector3(1.0, 1.0, 1.0)),
            "rotation_order": factory.request("str")(value="xyz"),
            "alpha": factory.request("float")(value=1.0),
            "matrix": factory.request("matrix4")(readonly=self._get_matrix),
            "rotation_quaternion": factory.request("quaternion")(readonly=self._get_rotation_quaternion),
        }

        # -- The matrix made from the values, or None when it is out of date
        self._matrix_cache: Matrix4 | None = None

        # -- Emitted when anything about the layer changes, its alpha included
        self.changed = signalling.WeakSignal()

        for label in ("position", "rotation", "scale", "rotation_order"):
            self.parameters[label].changed.connect(self._on_value_changed)
        self.parameters["alpha"].changed.connect(self._on_alpha_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def value(self, label: str, time: int = None):
        """
        Returns the value of one of the layer's parameters.

        Args:
            label: The parameter, such as "position".
            time: The time to read the value at.

        Returns:
            The value.

        """
        return self.parameters[label].get(time=time)

    # ------------------------------------------------------------------------------------------------------------------
    def _get_matrix(self, time: int = None) -> Matrix4:
        """
        Returns the matrix of the layer, made from its position, rotation and
        scale. It is only made again when one of them has changed.

        Args:
            time: The time to read the values at.

        Returns:
            The matrix of the layer, without its alpha.

        """
        if self._matrix_cache is not None:
            return self._matrix_cache

        self._matrix_cache = Matrix4.compose(
            position=self.value(label="position", time=time),
            rotation=Matrix3.from_euler(
                euler=self.value(label="rotation", time=time),
                order=self.value(label="rotation_order", time=time),
            ),
            scale=self.value(label="scale", time=time),
        )
        return self._matrix_cache

    # ------------------------------------------------------------------------------------------------------------------
    def _get_rotation_quaternion(self, time: int = None) -> Quaternion:
        """
        Returns the rotation of the layer as a quaternion.

        Args:
            time: The time to read the rotation at.

        Returns:
            The rotation as a Quaternion.

        """
        return Quaternion.from_euler(
            euler=self.value(label="rotation", time=time),
            order=self.value(label="rotation_order", time=time),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_value_changed(self, *args: Any) -> None:
        """
        Marks the matrix out of date and tells everything which reads it.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._matrix_cache = None
        self.parameters["matrix"].notify_changed()
        self.parameters["rotation_quaternion"].notify_changed()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_alpha_changed(self, *args: Any) -> None:
        """
        Tells the transform that the alpha has changed. The matrix of the layer
        does not include the alpha, so it is still up to date.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.changed.emit()


# ----------------------------------------------------------------------------------------------------------------------
class TransformTrait(skinned_alive.ItemTrait):
    """
    Gives an item a position, rotation and scale relative to its parent, made
    from a stack of layers. See the top of this module for how they combine.
    """
    identifier = 'transform'
    icon = resources.icon("axes")

    required_traits = [
        "hierarchical",
    ]

    # -- Layers are saved as values rather than matrices from version 2
    data_version = 2

    # -- The name of the first layer, which every transform has
    base_layer = "base"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the trait with only the base layer, at the identity.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(TransformTrait, self).__init__(*args, **kwargs)

        # -- The lowest layer comes first, which is always the base layer
        self._layers: list[TransformLayer] = [
            self._create_layer(layer_name=self.base_layer),
        ]
        self._active_layer: str | None = None

        # -- The last world matrix to be calculated, or None when it is out of
        # -- date. Read it through world_matrix().
        self._world_matrix: Matrix4 | None = None

        # -- Emitted when the world matrix goes out of date, whether this item
        # -- moved or something above it did. changed is only emitted for the
        # -- item which moved, so listen to this to follow a world position.
        self.world_changed = signalling.WeakSignal()
        self.item().trait("hierarchical").parent_changed.connect(self.clear_world_matrix)

        # -- Every layer combined, for other items to read
        self.declare_parameter(
            label="local_matrix",
            parameter_type="matrix4",
            readonly=self._get_local_matrix,
        )
        self.declare_parameter(
            label="world_matrix",
            parameter_type="matrix4",
            readonly=self._get_world_matrix,
        )

        # -- The labels the layers' parameters are registered under, so they
        # -- can be taken away again when the layers change
        self._layer_labels: list[str] = []
        self._register_layer_parameters()

    # -- Layers
    # ------------------------------------------------------------------------------------------------------------------
    def layers(self) -> list[str]:
        """
        Returns the name of every layer, lowest first. The first is always the
        base layer.

        Returns:
            A list of layer names.

        """
        return [
            layer.name
            for layer in self._layers
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def has_layer(self, layer_name: str) -> bool:
        """
        Returns whether this transform has a layer with the given name.

        Args:
            layer_name: The name of the layer to look for.

        Returns:
            True if the layer exists, False otherwise.

        """
        return layer_name in self.layers()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add transform layer")
    def add_layer(self, layer_name: str) -> None:
        """
        Adds a layer on top of the others. It has no effect until it is given a
        position, rotation, scale or matrix.

        Args:
            layer_name: The name of the new layer, which must not already exist.

        """
        if self.has_layer(layer_name=layer_name):
            raise ValueError(f"There is already a transform layer called {layer_name!r}")

        new_layer = self._create_layer(layer_name=layer_name)
        self._set_layer_list(layers=self._layers + [new_layer])

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove transform layer")
    def remove_layer(self, layer_name: str) -> None:
        """
        Removes a layer along with its values. The base layer cannot be removed.

        Args:
            layer_name: The name of the layer to remove.

        """
        self._validate_not_base(layer_name=layer_name)
        removed = self._layer(layer_name=layer_name)

        # -- A removed layer cannot stay active, so fall back to the base layer
        if self._active_layer == layer_name:
            self._set_active_layer_name(layer_name=None)

        remaining = [
            layer
            for layer in self._layers
            if layer is not removed
        ]
        self._set_layer_list(layers=remaining)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Rename transform layer")
    def rename_layer(self, layer_name: str, new_name: str) -> None:
        """
        Renames a layer. If it is the active layer it stays active. Its
        parameters are found by the new name, and keep their connections.

        A layer which belongs to the scene's transform stack is renamed with
        the stack's rename_layer, which renames it on every transform.

        Args:
            layer_name: The name of the layer, which cannot be the base layer.
            new_name: The new name, which no other layer may have.

        Returns:
            A pair of None for the caller and the layer with its previous name
            as the undo data, or IgnoreUndo when the name is unchanged.

        """
        self._validate_not_base(layer_name=layer_name)
        layer = self._layer(layer_name=layer_name)

        if new_name == layer_name:
            return None, skinned_alive.IgnoreUndo

        if not new_name:
            raise ValueError("A transform layer must have a name")

        if self.has_layer(layer_name=new_name):
            raise ValueError(f"There is already a transform layer called {new_name!r}")

        self._apply_layer_name(layer=layer, name=new_name)
        return None, (layer, layer_name)

    # ------------------------------------------------------------------------------------------------------------------
    @rename_layer.undoer
    def _undo_rename_layer(self, layer_name: str, new_name: str, undo_data: tuple) -> None:
        """
        Gives a layer back the name it had before rename_layer.

        Args:
            layer_name: The name it had.
            new_name: The name it was given.
            undo_data: The layer and its previous name.

        """
        layer, previous_name = undo_data
        self._apply_layer_name(layer=layer, name=previous_name)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set transform layer order")
    def set_layer_order(self, layer_names: Sequence[str]) -> None:
        """
        Places the given layers directly above the base layer, lowest first. Any
        layers which are not given stay in their current order above those.

        Args:
            layer_names: The names of the layers to place, lowest first.

        """
        for layer_name in layer_names:
            self._validate_not_base(layer_name=layer_name)

        # -- Look up every given layer, which also checks that they exist
        ordered = [
            self._layer(layer_name=layer_name)
            for layer_name in layer_names
        ]
        if len(set(layer_names)) != len(ordered):
            raise ValueError(f"A layer was given more than once in {layer_names}")

        # -- The base layer stays first, then the given layers, then the rest
        others = [
            layer
            for layer in self._layers[1:]
            if layer not in ordered
        ]
        self._set_layer_list(layers=[self._layers[0]] + ordered + others)

    # ------------------------------------------------------------------------------------------------------------------
    def get_layer_alpha(self, layer_name: str) -> float:
        """
        Returns how much of a layer is used, from 0.0 to 1.0.

        Args:
            layer_name: The name of the layer.

        Returns:
            The alpha of the layer.

        """
        return self._layer(layer_name=layer_name).value(label="alpha")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set transform layer alpha")
    def set_layer_alpha(self, layer_name: str, alpha: float) -> None:
        """
        Sets how much of a layer is used, from 0.0 to 1.0. The base layer is
        always fully used.

        Args:
            layer_name: The name of the layer, which cannot be the base layer.
            alpha: How much of the layer to use, from 0.0 to 1.0.

        """
        self._validate_not_base(layer_name=layer_name)
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"An alpha must be from 0.0 to 1.0, got {alpha}")

        self._layer(layer_name=layer_name).parameters["alpha"].set(alpha)

    # ------------------------------------------------------------------------------------------------------------------
    def active_layer(self) -> str | None:
        """
        Returns the name of the active layer, or None if there is not one

        Returns:
            The name of the active layer, or None.

        """
        return self._active_layer

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set active transform layer")
    def set_active_layer(self, layer_name: str | None) -> None:
        """
        Sets the layer to use when a method is not given a layer name. Use None
        to go back to the base layer.

        Args:
            layer_name: The name of the layer to make active, or None.

        """
        # -- Look the layer up first, so that a bad name raises and changes nothing
        if layer_name is not None:
            self._layer(layer_name=layer_name)

        self._set_active_layer_name(layer_name=layer_name)

    # -- Matrices
    # ------------------------------------------------------------------------------------------------------------------
    def matrix(self, layer_name: str | None = None) -> Matrix4:
        """
        Returns the matrix of one layer, without its alpha. Use local_matrix for
        all of the layers combined.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The matrix of the layer.

        """
        return self._layer(layer_name=layer_name).value(label="matrix")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set matrix")
    def set_matrix(
        self,
        matrix: Matrix4 | Sequence[Sequence[float]] | Sequence[float],
        layer_name: str | None = None,
    ) -> None:
        """
        Sets the position, rotation and scale of one layer from a matrix. As
        well as a Matrix4 this can be a 4x4 nested list or a flat list of 16
        values in row-major order. The rotation is taken in the layer's
        rotation order, so a rotation past 180 degrees comes back as the same
        turn within it, and shear is lost.

        Args:
            matrix: The new matrix of the layer.
            layer_name: The name of the layer, or None for the active layer.

        """
        # -- Convert first, so that a bad value changes nothing
        position, rotation, scale = Matrix4(matrix).decompose()
        layer = self._layer(layer_name=layer_name)

        layer.parameters["position"].set(position)
        layer.parameters["rotation"].set(rotation.to_euler(order=layer.value(label="rotation_order")))
        layer.parameters["scale"].set(scale)

    # ------------------------------------------------------------------------------------------------------------------
    def local_matrix(self) -> Matrix4:
        """
        Returns all of the layers combined, relative to the parent

        Returns:
            The combined matrix of every layer.

        """
        base, *others = self._layers
        result = base.value(label="matrix")
        for layer in others:

            # -- A driven alpha may be outside 0 to 1, so keep it within
            alpha = min(1.0, max(0.0, layer.value(label="alpha")))

            # -- Most items leave most layers alone, so skip those
            matrix = layer.value(label="matrix")
            if alpha > 0.0 and matrix != _IDENTITY:
                result = result @ matrix.faded(alpha=alpha)
        return result

    # ------------------------------------------------------------------------------------------------------------------
    def world_matrix(self) -> Matrix4:
        """
        Returns the matrix of this item relative to the world, with every layer
        applied. It is only calculated when something has changed since it was
        last asked for.

        Returns:
            The world matrix of this item.

        """
        # -- Only calculate it again when something has changed
        if self._world_matrix is not None:
            return self._world_matrix

        # -- Resolve ChildWorld = ParentWorld * ChildLocal
        parent = self._parent_transform()
        local = self.local_matrix()
        self._world_matrix = parent.world_matrix() @ local if parent else local
        return self._world_matrix

    # ------------------------------------------------------------------------------------------------------------------
    def base_world_matrix(self) -> Matrix4:
        """
        Returns the matrix of this item relative to the world, using only the
        base layer of this item and of every item above it

        Returns:
            The world matrix made from base layers only.

        """
        parent = self._parent_transform()
        base = self.matrix(layer_name=self.base_layer)
        return parent.base_world_matrix() @ base if parent else base

    # ------------------------------------------------------------------------------------------------------------------
    def parent_world_matrix(self) -> Matrix4:
        """
        Returns the matrix which the layers of this item are relative to.

        Returns:
            The world matrix of the parent, or the identity if there is no parent
            or it has no transform.

        """
        parent = self._parent_transform()
        return parent.world_matrix() if parent else Matrix4()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Retain world matrix")
    def retain_world_matrix(self, previous_parent_matrix: Matrix4) -> None:
        """
        Puts this item back where it was in the world before it was given its
        current parent. Only the base layer is changed, so every other layer, and
        whichever is active, stays as it is.

        A layer has no shear, so an item which was rotated under a parent with an
        uneven scale keeps its position but can not always keep its exact shape.
        A value which another parameter drives is left to its driver. Under a
        parent with a zero scale nothing can be retained, which is logged.

        Args:
            previous_parent_matrix: What parent_world_matrix gave before the
                parent changed.

        """
        # -- Leave the values exactly as they are when nothing would move
        parent_matrix = self.parent_world_matrix()
        if parent_matrix.is_close(previous_parent_matrix, tolerance=1e-12):
            return

        try:
            parent_inverse = parent_matrix.inverse()
        except ValueError:
            log.warning(f"{self.item()} moves with its new parent, as that has a zero scale")
            return

        # -- World = ParentWorld * Base * Layer1 * Layer2 ..., so the layers above
        # -- the base do not need to be known
        layer = self._layer(layer_name=self.base_layer)
        matrix = parent_inverse @ previous_parent_matrix @ layer.value(label="matrix")
        position, rotation, scale = matrix.decompose()

        values = dict(
            position=position,
            rotation=rotation.to_euler(order=layer.value(label="rotation_order")),
            scale=scale,
        )
        for label, value in values.items():
            self._set_unless_driven(
                layer=layer,
                label=label,
                value=value,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def clear_world_matrix(self) -> None:
        """
        Marks the world matrix of this item, and of everything below it, as out
        of date. Nothing is calculated until it is next asked for.

        """
        # -- A child can only be up to date if its parent is, so if this is
        # -- already clear then everything below it is too
        if self._world_matrix is None:
            return

        self._world_matrix = None
        for child in self.item().children():
            if child.has_trait("transform"):
                child.trait("transform").clear_world_matrix()

        # -- Tell everything once everything below is cleared too, so a
        # -- listener which reads a world matrix straight away gets the new one
        self.parameter("world_matrix").notify_changed()
        self.world_changed.emit()

    # -- Position, rotation and scale of one layer
    # ------------------------------------------------------------------------------------------------------------------
    def get_position(self, layer_name: str | None = None) -> Vector3:
        """
        Returns the position of a layer

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The position of the layer as a Vector3.

        """
        return self._layer(layer_name=layer_name).value(label="position")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set position")
    def set_position(self, position: Vector3 | Sequence[float], layer_name: str | None = None) -> None:
        """
        Sets the position of a layer from [x, y, z]

        Args:
            position: The new position.
            layer_name: The name of the layer, or None for the active layer.

        """
        # -- Convert first, so that a bad value changes nothing
        position = Vector3(position)
        self._layer(layer_name=layer_name).parameters["position"].set(position)

    # ------------------------------------------------------------------------------------------------------------------
    def get_euler_rotation(self, layer_name: str | None = None) -> Vector3:
        """
        Returns the rotation of a layer as [x, y, z] in degrees, in the layer's
        rotation order. This is the rotation as it was set, so it keeps turns
        past 180 degrees.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The rotation as a Vector3 of euler degrees.

        """
        return self._layer(layer_name=layer_name).value(label="rotation")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set rotation")
    def set_euler_rotation(self, euler_rotation: Vector3 | Sequence[float], layer_name: str | None = None) -> None:
        """
        Sets the rotation of a layer from [x, y, z] in degrees, in the layer's
        rotation order.

        Args:
            euler_rotation: The new rotation in euler degrees.
            layer_name: The name of the layer, or None for the active layer.

        """
        # -- Convert first, so that a bad value changes nothing
        euler_rotation = Vector3(euler_rotation)
        self._layer(layer_name=layer_name).parameters["rotation"].set(euler_rotation)

    # ------------------------------------------------------------------------------------------------------------------
    def get_quaternion_rotation(self, layer_name: str | None = None) -> Quaternion:
        """
        Returns the rotation of a layer as a quaternion [x, y, z, w]

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The rotation as a Quaternion.

        """
        return self._layer(layer_name=layer_name).value(label="rotation_quaternion")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set rotation")
    def set_quaternion_rotation(
        self,
        quaternion_rotation: Quaternion | Sequence[float],
        layer_name: str | None = None,
    ) -> None:
        """
        Sets the rotation of a layer from a quaternion [x, y, z, w]. It is
        stored as euler degrees in the layer's rotation order.

        Args:
            quaternion_rotation: The new rotation as a quaternion.
            layer_name: The name of the layer, or None for the active layer.

        """
        # -- Convert first, so that a bad value changes nothing
        quaternion_rotation = Quaternion(quaternion_rotation)
        layer = self._layer(layer_name=layer_name)

        euler_rotation = quaternion_rotation.to_euler(order=layer.value(label="rotation_order"))
        layer.parameters["rotation"].set(euler_rotation)

    # ------------------------------------------------------------------------------------------------------------------
    def get_scale(self, layer_name: str | None = None) -> Vector3:
        """
        Returns the scale of a layer as [x, y, z]

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The scale as a Vector3.

        """
        return self._layer(layer_name=layer_name).value(label="scale")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set scale")
    def set_scale(self, scale: Vector3 | Sequence[float], layer_name: str | None = None) -> None:
        """
        Sets the scale of a layer from [x, y, z]

        Args:
            scale: The new scale.
            layer_name: The name of the layer, or None for the active layer.

        """
        # -- Convert first, so that a bad value changes nothing
        scale = Vector3(scale)
        self._layer(layer_name=layer_name).parameters["scale"].set(scale)

    # ------------------------------------------------------------------------------------------------------------------
    def get_rotation_order(self, layer_name: str | None = None) -> str:
        """
        Returns the order the rotation of a layer is applied in.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            One of ROTATION_ORDERS, such as "xyz".

        """
        return self._layer(layer_name=layer_name).value(label="rotation_order")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set rotation order")
    def set_rotation_order(self, rotation_order: str, layer_name: str | None = None) -> None:
        """
        Sets the order the rotation of a layer is applied in. The euler values
        are kept as they are, so the layer turns to match the new order.

        Args:
            rotation_order: One of ROTATION_ORDERS, such as "zxy".
            layer_name: The name of the layer, or None for the active layer.

        """
        if rotation_order not in ROTATION_ORDERS:
            raise ValueError(f"{rotation_order!r} is not a rotation order, use one of {ROTATION_ORDERS}")

        self._layer(layer_name=layer_name).parameters["rotation_order"].set(rotation_order)

    # -- The changes themselves, which the methods above are built from. Each one
    # -- replaces a value rather than changing it in place, so that the undo can
    # -- keep the old one. Values within a layer are recorded by its parameters.
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set transform layers")
    def _set_layer_list(self, layers: list[TransformLayer]) -> None:
        """
        Replaces the list of layers.

        Args:
            layers: The new layers, lowest first.

        Returns:
            A pair of None for the caller and the previous list as the undo data,
            or IgnoreUndo when the list is unchanged.

        """
        if layers == self._layers:
            return None, skinned_alive.IgnoreUndo

        original_layers = self._layers
        self._layers = layers
        self._register_layer_parameters()
        self._matrix_changed()
        return None, original_layers

    # ------------------------------------------------------------------------------------------------------------------
    @_set_layer_list.undoer
    def _undo_set_layer_list(self, layers: list[TransformLayer], undo_data: list[TransformLayer]) -> None:
        """
        Puts back the list of layers which _set_layer_list replaced.

        Args:
            layers: The layers which were set.
            undo_data: The previous layers.

        """
        self._layers = undo_data
        self._register_layer_parameters()
        self._matrix_changed()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set active transform layer")
    def _set_active_layer_name(self, layer_name: str | None) -> None:
        """
        Replaces the name of the active layer.

        Args:
            layer_name: The name of the layer to make active, or None.

        Returns:
            A pair of None for the caller and the previous name as the undo data,
            or IgnoreUndo when the name is unchanged.

        """
        if layer_name == self._active_layer:
            return None, skinned_alive.IgnoreUndo

        # -- This does not move anything, so the world matrix is still correct
        original_layer_name = self._active_layer
        self._active_layer = layer_name
        self.changed.emit()
        return None, original_layer_name

    # ------------------------------------------------------------------------------------------------------------------
    @_set_active_layer_name.undoer
    def _undo_set_active_layer_name(self, layer_name: str | None, undo_data: str | None) -> None:
        """
        Puts back the active layer name which _set_active_layer_name replaced.

        Args:
            layer_name: The name which was set.
            undo_data: The previous name.

        """
        self._active_layer = undo_data
        self.changed.emit()

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_layer(self, layer_name: str) -> TransformLayer:
        """
        Creates a layer which tells this transform when it changes.

        Args:
            layer_name: The name of the layer.

        Returns:
            The new layer.

        """
        layer = TransformLayer(name=layer_name)
        layer.changed.connect(self._on_layer_changed)
        return layer

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_layer_name(self, layer: TransformLayer, name: str) -> None:
        """
        Stores the name of a layer, along with everything which goes by it.

        Args:
            layer: The layer.
            name: Its new name.

        """
        if self._active_layer == layer.name:
            self._active_layer = name

        # -- This does not move anything, so the world matrix is still correct
        layer.name = name
        self._register_layer_parameters()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _register_layer_parameters(self) -> None:
        """
        Makes the parameters of the current layers available on this trait,
        taking away those of layers which are no longer here. The base layer's
        are under plain labels and every other layer's under
        layer.<name>.<value>. The base layer has no alpha.

        """
        for label in self._layer_labels:
            self.remove_parameter(label)
        self._layer_labels = []

        for layer in self._layers:
            is_base = layer.name == self.base_layer

            for name, parameter in layer.parameters.items():
                if is_base and name == "alpha":
                    continue

                label = name if is_base else f"layer.{layer.name}.{name}"
                self.register_parameter(label, parameter)
                self._layer_labels.append(label)

    # ------------------------------------------------------------------------------------------------------------------
    def _get_local_matrix(self, time: int = None) -> Matrix4:
        """
        Returns every layer combined, for the local_matrix parameter.

        Args:
            time: The time to read the value at.

        Returns:
            The local matrix.

        """
        return self.local_matrix()

    # ------------------------------------------------------------------------------------------------------------------
    def _get_world_matrix(self, time: int = None) -> Matrix4:
        """
        Returns the world matrix, for the world_matrix parameter.

        Args:
            time: The time to read the value at.

        Returns:
            The world matrix.

        """
        return self.world_matrix()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_layer_changed(self, *args: Any) -> None:
        """
        Called when any value of a layer changes, whether it was set or the
        parameter driving it changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._matrix_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def _layer(self, layer_name: str | None) -> TransformLayer:
        """
        Returns the named layer. If no name is given this is the active layer,
        or the base layer when no layer is active.

        Args:
            layer_name: The name of the layer, or None.

        Returns:
            The layer, raising KeyError if there is no layer with that name.

        """
        if layer_name is None:
            layer_name = self._active_layer or self.base_layer

        for layer in self._layers:
            if layer.name == layer_name:
                return layer
        raise KeyError(f"There is no transform layer called {layer_name!r}")

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_not_base(self, layer_name: str) -> None:
        """
        Raises ValueError if the given name is the base layer, which cannot be
        removed, moved, renamed or given an alpha.

        Args:
            layer_name: The name of the layer to check.

        """
        if layer_name == self.base_layer:
            raise ValueError("The base layer cannot be removed, moved, renamed or given an alpha")

    # ------------------------------------------------------------------------------------------------------------------
    def _matrix_changed(self) -> None:
        """
        Marks the world matrix out of date and emits changed. Called after
        anything which moves this item.

        """
        # -- Everything which moves this item calls this afterwards. Clear before
        # -- emitting, so that listeners see the new position.
        self.clear_world_matrix()
        self.parameter("local_matrix").notify_changed()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _parent_transform(self) -> "TransformTrait | None":
        """
        Returns the transform trait of the parent item.

        Returns:
            The parent's TransformTrait, or None if there is no parent or the
            parent has no transform.

        """
        parent = self.item().parent()
        if parent is None or not parent.has_trait("transform"):
            return None
        return parent.trait("transform")

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        This function is expected to serialise everything about this trait into a json
        serialisable dictionary.

        Returns:
            A dictionary which can be saved as JSON.

        """
        data = dict(
            layers=[],
            active_layer=self._active_layer,
        )

        for layer in self._layers:
            data["layers"].append(
                dict(
                    name=layer.name,
                    position=layer.value(label="position").tolist(),
                    rotation=layer.value(label="rotation").tolist(),
                    scale=layer.value(label="scale").tolist(),
                    rotation_order=layer.value(label="rotation_order"),
                    alpha=layer.value(label="alpha"),
                )
            )

        return data

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        This is expected to update the state of this trait based on the data
        provided.

        A value whose parameter is already driven, such as a layer alpha
        driven by the transform stack, is left to its driver.

        Args:
            data: A dictionary given by serialise.

        Returns:
            An empty list, as nothing here can be left out.

        """
        for entry in data.get("layers", []):
            layer_name = entry["name"]

            # -- Every transform already has the base layer
            if not self.has_layer(layer_name):
                self.add_layer(layer_name)
            layer = self._layer(layer_name=layer_name)

            values = dict(
                rotation_order=entry["rotation_order"],
                position=Vector3(entry["position"]),
                rotation=Vector3(entry["rotation"]),
                scale=Vector3(entry["scale"]),
            )
            for label, value in values.items():
                self._set_unless_driven(
                    layer=layer,
                    label=label,
                    value=value,
                )

            # -- The base layer is always fully used, so it has no alpha to set
            if layer_name != self.base_layer:
                self._set_unless_driven(
                    layer=layer,
                    label="alpha",
                    value=float(entry["alpha"]),
                )

        if data.get("active_layer") in self.layers():
            self._active_layer = data["active_layer"]

        return []

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _set_unless_driven(layer: TransformLayer, label: str, value: Any) -> None:
        """
        Sets one of a layer's parameters, unless another parameter drives it.

        Args:
            layer: The layer.
            label: The parameter, such as "position".
            value: The value to set.

        """
        parameter = layer.parameters[label]
        if not parameter.is_driven():
            parameter.set(value)


# -- For comparing against, do not change it
_IDENTITY = Matrix4()
