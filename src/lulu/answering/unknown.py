"""The unknown signal: how the model marks an answer the Knowledge base does not hold."""

import re

UNKNOWN_SIGNAL = "[[unknown]]"
_SIGNAL_PATTERN = re.compile(re.escape(UNKNOWN_SIGNAL), re.IGNORECASE)


def parse_reply(reply: str) -> tuple[str, bool]:
    """Return the reply without the signal, and whether the signal was in it."""
    answer, count = _SIGNAL_PATTERN.subn("", reply)
    return answer.strip(), count > 0


def split_visible(text: str) -> tuple[str, str]:
    """Remove the signal; return text safe to stream and a tail that may be a partial signal."""
    visible = _SIGNAL_PATTERN.sub("", text)
    for size in range(len(UNKNOWN_SIGNAL) - 1, 0, -1):
        if visible.lower().endswith(UNKNOWN_SIGNAL[:size]):
            return visible[:-size], visible[-size:]
    return visible, ""
