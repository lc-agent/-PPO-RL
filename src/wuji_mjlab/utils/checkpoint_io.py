"""Publish checkpoints atomically and retain only numbered model files."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Callable

_MODEL = re.compile(r"model_(\d+)\.pt")


def atomic_checkpoint(path: str | Path, write: Callable[[Path], None]) -> None:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
  os.close(fd)
  temporary = Path(name)
  try:
    write(temporary)
    with temporary.open("rb") as stream:
      os.fsync(stream.fileno())
    temporary.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
      os.fsync(directory_fd)
    finally:
      os.close(directory_fd)
  finally:
    temporary.unlink(missing_ok=True)


def prune_checkpoints(directory: str | Path, keep_last: int) -> list[Path]:
  """Zero keeps everything; positive values retain the newest numeric iterations."""
  if not isinstance(keep_last, int) or keep_last < 0:
    raise ValueError("checkpoint_keep_last must be a non-negative integer")
  if keep_last == 0:
    return []
  models = []
  for path in Path(directory).iterdir():
    match = _MODEL.fullmatch(path.name)
    if match and path.is_file() and not path.is_symlink():
      models.append((int(match[1]), path))
  removed = []
  for _, path in sorted(models, reverse=True)[keep_last:]:
    path.unlink(missing_ok=True)
    removed.append(path)
  return removed
