from skinned_alive import Parameter


# ----------------------------------------------------------------------------------------------------------------------
class FloatParameter(Parameter):
    """
    Holds a float. Ints are accepted when set and stored as floats.
    """
    identifier = "float"
    of_type = float

    # ------------------------------------------------------------------------------------------------------------------
    def validate(self, value):
        """
        Accepts floats and ints, but not bools, storing them as a float.

        Args:
            value: The value to check.

        Returns:
            The value as a float.

        """
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value)

        return super().validate(value=value)


# ----------------------------------------------------------------------------------------------------------------------
class IntParameter(Parameter):
    """
    Holds an int. Bools are refused even though Python treats them as ints.
    """
    identifier = "int"
    of_type = int

    # ------------------------------------------------------------------------------------------------------------------
    def validate(self, value):
        """
        Accepts ints, but not bools.

        Args:
            value: The value to check.

        Returns:
            The value.

        """
        if isinstance(value, bool):
            raise TypeError(f"{type(self).__name__} needs an int, not a bool")

        return super().validate(value=value)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def accepts_type(cls, of_type) -> bool:
        """
        Returns whether a parameter of the given type may drive this one,
        refusing bools to match validate.

        Args:
            of_type: The type held by the would-be driver.

        Returns:
            True if it may drive this parameter, False otherwise.

        """
        if issubclass(of_type, bool):
            return False

        return super().accepts_type(of_type=of_type)


# ----------------------------------------------------------------------------------------------------------------------
class StringParameter(Parameter):
    """
    Holds a string.
    """
    identifier = "str"
    of_type = str


# ----------------------------------------------------------------------------------------------------------------------
class BoolParameter(Parameter):
    """
    Holds a bool.
    """
    identifier = "bool"
    of_type = bool
