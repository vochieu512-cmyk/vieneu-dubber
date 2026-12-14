from __future__ import annotations

from collections.abc import Iterable


def _format_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(seconds * 1000 + 0.5))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def format_srt(segments: Iterable[tuple[float, float, str]]) -> str:
    blocks: list[str] = []
    for start, end, text in segments:
        clean_text = " ".join(text.split())
        if not clean_text or end <= start:
            continue
        blocks.append(
            f"{len(blocks) + 1}\n"
            f"{_format_timestamp(start)} --> {_format_timestamp(end)}\n"
            f"{clean_text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")
