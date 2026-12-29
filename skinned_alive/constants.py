# -- The environment variable listing extra folders to load plugins from, separated
# -- by semicolons. Every plugin factory (traits, tools, libraries and so on) reads it.
PLUGIN_ENVVAR = "SKINNED_ALIVE_PLUGIN_PATHS"

# -- The trait which every item is given: its name, visibility and deleting it.
# -- This is the one trait which the core and the viewport may ask for by name.
DEFAULT_TRAIT = "default"

# -- The file names every plugin factory loads plugins from. Only source files,
# -- as the factories would otherwise also load the .pyc copies Python leaves in
# -- __pycache__. Those are not checked against their source, so a stale copy
# -- could replace a plugin which has since been edited.
PLUGIN_FILENAME_FILTER = r".*\.py$"

# -- Where the project is on the web
GITHUB_URL = "https://github.com/mikemalinowski/skinned_alive"
