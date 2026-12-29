"""
The ground grid drawn beneath the scene, and the preferences for how it looks.

It belongs to the viewport rather than to any item, so it is not a drawable.
"""
import pygfx as gfx

from .. import preferences

# -- The ids of the preferences the grid follows
SIZE_PREFERENCE = "viewport.grid.size"
SPACING_PREFERENCE = "viewport.grid.spacing"
OPACITY_PREFERENCE = "viewport.grid.opacity"
GRID_PREFERENCES = (
    SIZE_PREFERENCE,
    SPACING_PREFERENCE,
    OPACITY_PREFERENCE,
)

# -- The display setting of a viewport for whether its grid is shown
GRID_VISIBLE_SETTING = "grid.visible"

# -- How many parts the minor lines split the space between two major lines into
MINOR_DIVISIONS = 4

# -- The closest the major lines can be, as the grid cannot be drawn with none
# -- of the space between them left
SMALLEST_SPACING = 0.001

# -- Anything fainter than this is left out, so that the holes in the grid do not
# -- hide what is behind them. It is a part of the opacity of the grid, or a faint
# -- grid would be left out altogether.
ALPHA_TEST = 0.1

preferences.declare_preference(
    preference_id=SIZE_PREFERENCE,
    label="Grid Size (0 is endless)",
    default_value=0.0,
    ui_type="float",
    owner=__name__,
)
preferences.declare_preference(
    preference_id=SPACING_PREFERENCE,
    label="Grid Spacing",
    default_value=100.0,
    ui_type="float",
    owner=__name__,
)
preferences.declare_preference(
    preference_id=OPACITY_PREFERENCE,
    label="Grid Opacity (0 to 1)",
    default_value=0.5,
    ui_type="float",
    owner=__name__,
)


# ----------------------------------------------------------------------------------------------------------------------
def build_ground_grid() -> gfx.Grid:
    """
    Builds the ground grid, looking the way the preferences say.

    Returns:
        A pygfx grid on the ground plane, centred on the origin.

    """
    grid = gfx.Grid(
        None,
        gfx.GridMaterial(
            thickness_space="screen",
            major_thickness=1.5,
            minor_thickness=0.5,
            axis_thickness=2.0,
            major_color="#2d3238",
            minor_color="#3a4047",
        ),
        orientation="xz",
    )
    apply_grid_preferences(grid=grid)
    return grid


# ----------------------------------------------------------------------------------------------------------------------
def apply_grid_preferences(grid: gfx.Grid, is_shown: bool = True) -> None:
    """
    Makes a ground grid look the way the preferences say. The preferences can
    hold any number, so each is kept to what can be drawn.

    Args:
        grid: The grid, as given by build_ground_grid.
        is_shown: False to hide it, whatever the preferences say.

    """
    size = max(0.0, preferences.number_preference(preference_id=SIZE_PREFERENCE))
    spacing = max(SMALLEST_SPACING, preferences.number_preference(preference_id=SPACING_PREFERENCE))
    opacity = min(1.0, max(0.0, preferences.number_preference(preference_id=OPACITY_PREFERENCE)))

    grid.material.major_step = spacing
    grid.material.minor_step = spacing / MINOR_DIVISIONS

    # -- With no opacity there is nothing to draw
    grid.visible = is_shown and opacity > 0.0
    grid.material.opacity = opacity
    grid.material.alpha_test = ALPHA_TEST * opacity

    # -- An endless grid follows the camera, and ignores its scale. It is put
    # -- back at the origin in case it had a size before.
    grid.material.infinite = size == 0.0
    if grid.material.infinite:
        grid.local.position = (0.0, 0.0, 0.0)
        grid.local.scale = (1.0, 1.0, 1.0)
        return

    # -- Otherwise it is a unit square with one corner at its position, so it
    # -- is moved back by half its size to centre it on the origin
    grid.local.position = (-size / 2, 0.0, -size / 2)
    grid.local.scale = (size, size, 1.0)
