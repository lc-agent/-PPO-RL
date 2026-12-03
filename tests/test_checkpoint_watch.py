"""Checkpoint publishing races and numeric ordering, without GPU dependencies."""
import os
from pathlib import Path
import tempfile
import unittest

from wuji_mjlab.utils.checkpoint_watch import CheckpointCatalog


class CheckpointCatalogTests(unittest.TestCase):
  def test_orders_iterations_numerically_and_ignores_temporary_files(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      for name in ("model_2.pt", "model_10.pt", "model_1.pt", ".model_20.tmp", "model_latest.pt"):
        (root / name).write_bytes(b"checkpoint")
      catalog = CheckpointCatalog(root, settle_seconds=1)
      self.assertEqual(catalog.ready(now=10), [])
      self.assertEqual([p.name for p in catalog.ready(now=11)],
                       ["model_1.pt", "model_2.pt", "model_10.pt"])

  def test_growing_or_rewritten_file_must_settle_again(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "model_0.pt"
      path.write_bytes(b"a")
      catalog = CheckpointCatalog(path.parent, settle_seconds=1)
      catalog.ready(now=0)
      path.write_bytes(b"ab")
      self.assertEqual(catalog.ready(now=1), [])
      self.assertEqual(catalog.ready(now=2), [path])
      stamp = path.stat().st_mtime_ns
      os.utime(path, ns=(stamp + 1, stamp + 1))
      self.assertEqual(catalog.ready(now=3), [])
      self.assertEqual(catalog.ready(now=4), [path])

  def test_empty_and_deleted_files_are_not_available(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "model_0.pt"
      path.touch()
      catalog = CheckpointCatalog(path.parent, settle_seconds=0)
      self.assertEqual(catalog.ready(now=0), [])
      path.write_bytes(b"saved")
      self.assertEqual(catalog.ready(now=1), [path])
      path.unlink()
      self.assertEqual(catalog.ready(now=2), [])


if __name__ == "__main__":
  unittest.main()
