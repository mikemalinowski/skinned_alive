"""
Says whether the Python which runs this has every package of requirements.txt, at the
version it asks for. It exits with 0 if so, and otherwise with 1 after printing what is
missing. Only the standard library is used, as nothing else may be installed yet.

run_skinned_alive.bat uses this to know whether there is anything to install.
"""
import importlib.metadata
import pathlib
import sys

REQUIREMENTS = pathlib.Path(__file__).resolve().parent.parent / "requirements.txt"


# ----------------------------------------------------------------------------------------------------------------------
def missing_requirements(path: pathlib.Path) -> list[str]:
    """
    Finds the requirements which are not installed, or are at another version.

    Args:
        path: The requirements file. Each line is a comment or name==version.

    Returns:
        The lines which are not met, such as "numpy==2.5.5".

    """
    missing = []
    for line in path.read_text(encoding="utf-8").splitlines():
        requirement = line.partition("#")[0].strip()
        if not requirement:
            continue

        name, _, version = requirement.partition("==")
        try:
            installed = importlib.metadata.version(name.strip())
        except importlib.metadata.PackageNotFoundError:
            installed = None

        if installed != version.strip():
            missing.append(requirement)
    return missing


if __name__ == "__main__":
    found = missing_requirements(path=REQUIREMENTS)
    if found:
        print("To install: " + ", ".join(found))
    sys.exit(1 if found else 0)
