"""
@author Concordance / Rémy SIAHAAN
"""

import functools

import regex

from mistral_sae.logging import logger


def chunk_text(
        text: str,
        /,
        max_len: int = 2048,
        prefer_linebreak: bool = False,
        min_linebreak_frac: float = 0.5,
        ) -> list[str]:
    """
    Split `text` into chunks of at most `max_len` characters, preserving Unicode grapheme clusters.

    If `prefer_linebreak` is True, when the current chunk reaches `max_len` the function will try
    to backtrack to the last newline character ("\\n") inside the chunk. The cut is moved to that
    newline only if its position is at or after `min_linebreak_frac * max_len`. Otherwise the
    chunk is cut at the hard `max_len` boundary.
    """
    graphemes = regex.findall(r"\X", text)
    out: list[str] = []
    buf: list[str] = []
    current_len = 0

    for g in graphemes:
        buf.append(g)
        current_len += len(g)

        if current_len >= max_len:
            if prefer_linebreak:
                joined = "".join(buf)
                idx = joined.rfind("\n")
                threshold = int(max_len * min_linebreak_frac)
                if idx != -1 and idx >= threshold:
                    out.append(joined[: idx + 1])
                    remainder = joined[idx + 1:]
                    buf = regex.findall(r"\X", remainder)
                    current_len = sum(len(x) for x in buf)
                    continue

            out.append("".join(buf))
            buf = []
            current_len = 0

    if buf:
        out.append("".join(buf))

    return out


def logwarn(reason: str):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # warnings.warn(f"{fn.__qualname__}: {reason}", RuntimeWarning, stacklevel=2)
            logger.warning(f"{fn.__qualname__}: {reason}")
            return fn(*args, **kwargs)

        return wrapper

    return deco
