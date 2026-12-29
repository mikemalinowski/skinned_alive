"""
What a tool says to the user, such as why it refused to do something. See
App.send_message.
"""
import dataclasses
import enum


# ----------------------------------------------------------------------------------------------------------------------
class MessageKind(enum.Enum):
    """
    What a message is about, which decides how it is shown.
    """

    # -- Nothing was done, and the message says why
    REFUSAL = "refusal"

    # -- It was done, but not for everything which was asked
    PARTIAL = "partial"

    # -- It was done
    SUCCESS = "success"


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Message:
    """
    Something said to the user.
    """
    text: str
    kind: MessageKind

    # -- What said it, such as the identifier of a tool
    source: str

    # -- Whether to show it over the viewports. All of them are in the log.
    in_view: bool
