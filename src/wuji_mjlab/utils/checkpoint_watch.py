# SPDX-License-Identifier: Apache-2.0
"""Discover complete checkpoints without racing a trainer's writes."""

from __future__ import annotations

import re
import time
from pathlib import Path

_MODEL = re.compile(r"model_(\d+)\.pt$")


class CheckpointCatalog:
  def __init__(self, directory: Path, settle_seconds: float = 1.0):
    if settle_seconds < 0:
      raise ValueError("settle_seconds must be non-negative")
    self.directory = Path(directory)
    self.settle_seconds = settle_seconds
    self._observed: dict[str, tuple[int, int, float]] = {}

  def ready(self, now: float | None = None) -> list[Path]:
    now = time.monotonic() if now is None else now
    ready: list[tuple[int, Path]] = []
    observed = {}
    for path in self.directory.glob("model_*.pt"):
      match = _MODEL.fullmatch(path.name)
      if match is None:
        continue
      try:
        stat = path.stat()
      except FileNotFoundError:
        continue
      signature = (stat.st_size, stat.st_mtime_ns)
      previous = self._observed.get(path.name)
      since = previous[2] if previous and previous[:2] == signature else now
      observed[path.name] = (*signature, since)
      if stat.st_size > 0 and now - since >= self.settle_seconds:
        ready.append((int(match[1]), path))
    self._observed = observed
    return [path for _, path in sorted(ready)]
