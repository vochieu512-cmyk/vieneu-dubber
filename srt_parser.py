from __future__ import annotations

import re
from dataclasses import dataclass


TIME_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})")
TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")


@dataclass(frozen=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str


def _timestamp_ms(match: re.Match[str]) -> int:
    hours, minutes, seconds, fraction = match.groups()
    milliseconds = int((fraction + "000")[:3])
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + milliseconds


def parse_srt(contents: str) -> list[Cue]:
    contents = contents.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", contents.strip()):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        time_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_index is None:
            continue

        left, right = lines[time_index].split("-->", 1)
        start_match = TIME_RE.search(left)
        end_match = TIME_RE.search(right)
        if not start_match or not end_match:
            continue

        text = " ".join(TAG_RE.sub("", line) for line in lines[time_index + 1 :])
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        start_ms = _timestamp_ms(start_match)
        end_ms = _timestamp_ms(end_match)
        if end_ms <= start_ms:
            continue
        cues.append(Cue(start_ms=start_ms, end_ms=end_ms, text=text))
    return sorted(cues, key=lambda cue: cue.start_ms)
