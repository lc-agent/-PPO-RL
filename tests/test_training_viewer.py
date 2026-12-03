"""A failed reload must leave the policy currently being displayed intact."""
from collections import deque
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from mjlab.viewer.base import ViewerAction
from wuji_mjlab.utils.training_viewer import TrainingViewer


class TrainingViewerTests(unittest.TestCase):
  def make_viewer(self):
    viewer = TrainingViewer.__new__(TrainingViewer)
    viewer._available = [Path("model_9.pt")]
    viewer.history = deque()
    viewer.policy = object()
    viewer.reload_error = ""
    viewer._ckpt_mgr = SimpleNamespace(current_name="Waiting for checkpoint")
    return viewer

  def test_partial_first_checkpoint_is_retried_without_replacing_policy(self):
    viewer = self.make_viewer()
    old_policy = viewer.policy
    viewer._load_policy = Mock(side_effect=EOFError("still being written"))
    self.assertTrue(viewer._handle_custom_action(ViewerAction.FETCH_CHECKPOINT, "latest"))
    self.assertIs(viewer.policy, old_policy)
    self.assertFalse(viewer.history)
    self.assertIn("EOFError", viewer.reload_error)

  def test_failed_later_checkpoint_preserves_loaded_policy_and_name(self):
    viewer = self.make_viewer()
    viewer.history.append("model_5.pt")
    viewer._ckpt_mgr.current_name = "model_5.pt"
    viewer._ckpt_mgr.fetch_available = viewer._entries
    viewer._ckpt_mgr.load_checkpoint = Mock(side_effect=RuntimeError("incompatible model"))
    viewer._ckpt_user_event = Event()
    viewer._ckpt_dropdown = SimpleNamespace(options=[], value="model_5.pt")
    old_policy = viewer.policy
    self.assertTrue(viewer._handle_custom_action(ViewerAction.FETCH_CHECKPOINT, "latest"))
    self.assertIs(viewer.policy, old_policy)
    self.assertEqual(viewer._ckpt_mgr.current_name, "model_5.pt")
    self.assertIn("incompatible model", viewer.reload_error)


if __name__ == "__main__":
  unittest.main()
