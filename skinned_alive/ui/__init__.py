"""
The Qt side of Skinned Alive. The App holds everything which works without a
window; this holds what joins it to Qt widgets and events.
"""
from .canvas import create_canvas, draw_to_screen
from .keys import from_qt_event, install_key_filter, KeyFilter
from .splash import show_splash_screen
from .taskbar import use_own_taskbar_icon
