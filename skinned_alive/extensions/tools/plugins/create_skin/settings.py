"""
The settings of Create Skin, which the window changes and the solve reads.
"""
import skinned_alive

METHOD = "internal.create_skin.method"
FALLOFF = "internal.create_skin.falloff"
RESOLUTION = "internal.create_skin.resolution"
ALPHA = "internal.create_skin.alpha"
MAX_DISTANCE = "internal.create_skin.max_distance"
SKIP_BACK_FACES = "internal.create_skin.skip_back_faces"

METHODS = {
    "geodesic_voxel": "Geodesic Voxel",
    "linear_distance": "Linear Distance",
    "copy_from_mesh": "Copy from Mesh",
}

PREFERENCES = [
    skinned_alive.preferences.Preference(
        preference_id=METHOD,
        label="Skin Method",
        default_value="geodesic_voxel",
        ui_type="string",
    ),
    skinned_alive.preferences.Preference(
        preference_id=FALLOFF,
        label="Skin Falloff",
        default_value=2.0,
        ui_type="float",
    ),
    skinned_alive.preferences.Preference(
        preference_id=RESOLUTION,
        label="Voxel Resolution",
        default_value=254,
        ui_type="int",
    ),
    skinned_alive.preferences.Preference(
        preference_id=ALPHA,
        label="Voxel Alpha",
        default_value=0.7,
        ui_type="float",
    ),
    skinned_alive.preferences.Preference(
        preference_id=MAX_DISTANCE,
        label="Copy Max Distance",
        default_value=0.0,
        ui_type="float",
    ),
    skinned_alive.preferences.Preference(
        preference_id=SKIP_BACK_FACES,
        label="Copy Skips Back Faces",
        default_value=True,
        ui_type="bool",
    ),
]
