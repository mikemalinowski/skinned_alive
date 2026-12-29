import os



# ----------------------------------------------------------------------------------------------------------------------
def get(name):
    """
    Builds the path of a file in the package's resources folder.

    Args:
        name: The file name, extension included.

    Returns:
        The absolute path of the resource.

    """
    return os.path.join(
        os.path.dirname(__file__),
        "resources",
        name,
    )


# ----------------------------------------------------------------------------------------------------------------------
def icon(name):
    """
    Finds an icon by name. This is the svg in the icons folder when there is
    one, as that is sharp at any size, and otherwise the png in the resources
    folder.

    Args:
        name: The icon's name, without an extension.

    Returns:
        The absolute path of the icon.

    """
    svg = get(os.path.join("icons", f"{name}.svg"))
    if os.path.exists(svg):
        return svg
    return get(f"{name}.png")


# ----------------------------------------------------------------------------------------------------------------------
def app_icon():
    """
    Builds the path of the application's icon.

    Returns:
        The absolute path of the app icon.

    """
    return icon("app")

