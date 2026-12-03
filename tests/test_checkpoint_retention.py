"""Interrupted writes must never replace or remove the last good checkpoint."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from wuji_mjlab.utils.checkpoint_io import atomic_checkpoint, prune_checkpoints


class CheckpointRetentionTests(unittest.TestCase):
  def test_failed_write_preserves_committed_checkpoint_and_cleans_temporary(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      old = root / "model_100.pt"
      old.write_bytes(b"last good checkpoint")
      def fail(path):
        path.write_bytes(b"incomplete")
        self.assertEqual(old.read_bytes(), b"last good checkpoint")
        raise OSError("disk full")
      with self.assertRaises(OSError):
        atomic_checkpoint(root / "model_200.pt", fail)
      self.assertEqual(list(root.iterdir()), [old])
      self.assertEqual(old.read_bytes(), b"last good checkpoint")

  def test_numeric_retention_only_removes_numbered_model_files(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      for name in ("model_9.pt", "model_100.pt", "model_20.pt", "model_latest.pt", "notes.pt"):
        (root / name).write_bytes(b"saved")
      (root / "model_300.pt").mkdir()
      atomic_checkpoint(root / "model_200.pt", lambda p: p.write_bytes(b"new"))
      removed = prune_checkpoints(root, 1)
      self.assertEqual({p.name for p in removed}, {"model_9.pt", "model_20.pt", "model_100.pt"})
      self.assertEqual((root / "model_200.pt").read_bytes(), b"new")
      self.assertTrue((root / "notes.pt").exists())
      self.assertTrue((root / "model_latest.pt").exists())
      self.assertTrue((root / "model_300.pt").is_dir())

  def test_runner_publishes_loadable_state_before_pruning_and_preserves_metadata(self):
    import torch
    from wuji_mjlab.rl.runner import WujiOnPolicyRunner
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root / "model_100.pt").write_bytes(b"old")
      env = SimpleNamespace(common_step_counter=12345, max_common_steps=2500000,
        _adaptive_episode_curriculum=0.7, _reorient_success_curriculum=0.4)
      runner = object.__new__(WujiOnPolicyRunner)
      runner.env = SimpleNamespace(unwrapped=env)
      runner.cfg = {"checkpoint_keep_last": 1, "upload_model": True}
      runner.current_learning_iteration = 200
      runner._final_iteration = 200
      runner.alg = SimpleNamespace(save=lambda: {"weights": torch.arange(4)})
      uploads = []
      def uploaded(path, iteration):
        self.assertEqual(Path(path).name, "model_200.pt")
        self.assertEqual(iteration, 200)
        self.assertEqual([p.name for p in root.glob("*.pt")], ["model_200.pt"])
        uploads.append(torch.load(path, weights_only=False))
      runner.logger = SimpleNamespace(save_model=uploaded)
      runner.save(str(root / "model_200.pt"))
      saved = uploads[0]
      self.assertEqual(saved["infos"]["env_state"]["common_step_counter"], 12345)
      self.assertEqual(saved["infos"]["wuji_training_state"]["curriculum"]["_adaptive_episode_curriculum"], 0.7)
      self.assertTrue(runner.cfg["upload_model"])


if __name__ == "__main__":
  unittest.main()
