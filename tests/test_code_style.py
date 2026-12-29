"""
Fails when any file in skinned_alive breaks a rule of codestyle.md which
stylecheck.py can check.
"""
import os

# -- Importable because pyproject.toml puts the project root on pytest's path
import stylecheck


# ----------------------------------------------------------------------------------------------------------------------
def test_library_follows_code_style():
    """
    Checks the whole library, listing every problem in the failure message.

    """
    problems = stylecheck.check_folder(folder=stylecheck.FOLDER)
    assert not problems, "\n".join(problems)
