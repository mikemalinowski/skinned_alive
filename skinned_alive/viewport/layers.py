"""
The render layers drawables put their pygfx objects in, so that what is drawn
on top of what does not depend on which plugins know about each other. Set one
as the render_order of a world object:

    self.line.render_order = skinned_alive.viewport.layers.EDGES

Within a layer pygfx sorts as it would anyway. Opaque objects which are depth
tested mostly hide each other correctly whatever their layer. The layer matters
for anything drawn over others (depth_test=False), for transparency, and for
lines and points lying on a surface.

The viewport draws everything from EDGES up to XRAY a little nearer the camera, so
that a surface does not cover half of the lines and points which lie on it.
"""

# -- Surfaces, such as meshes
SURFACE = 0

# -- Lines on a surface, such as a wireframe
EDGES = 10

# -- Marks round points on a surface, such as those of locked vertices
POINT_MARKS = 15

# -- Points on a surface, such as vertices
POINTS = 20

# -- Surfaces which can not be seen but can still be clicked, so after everything on or
# -- behind them, which they would otherwise hide
SEE_THROUGH = 25

# -- Things seen through surfaces, such as bones inside a mesh
XRAY = 30

# -- Text and markers over everything in the scene
ANNOTATION = 40
