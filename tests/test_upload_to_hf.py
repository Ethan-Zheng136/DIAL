"""Check upload destinations without contacting Hugging Face."""

import importlib.util
import io
import sys
import types
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch


def load_uploader():
    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = MagicMock()
    hub.create_repo = MagicMock()
    path = Path(__file__).resolve().parents[1] / "scripts" / "upload_to_hf.py"
    spec = importlib.util.spec_from_file_location("upload_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"huggingface_hub": hub}):
        spec.loader.exec_module(module)
    return module


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.module = load_uploader()

    def test_checkpoint_destination(self):
        api = MagicMock()
        with patch.object(self.module, "CHECKPOINTS", {}), redirect_stdout(io.StringIO()):
            self.module.upload_checkpoints(api, "test-org")
        self.module.create_repo.assert_called_once_with(
            "test-org/StyleShield", repo_type="model", private=True, exist_ok=True
        )
        self.assertEqual(api.upload_file.call_args.kwargs["repo_id"], "test-org/StyleShield")

    def test_dataset_destination(self):
        api = MagicMock()
        with patch.object(self.module, "DATASETS", {}), redirect_stdout(io.StringIO()):
            self.module.upload_dataset(api, "test-org")
        self.module.create_repo.assert_called_once_with(
            "test-org/StyleShield-data", repo_type="dataset", private=True, exist_ok=True
        )
        self.assertEqual(api.upload_file.call_args.kwargs["repo_id"], "test-org/StyleShield-data")

    def test_cli_requires_namespace_before_api_access(self):
        with patch.object(sys, "argv", ["upload_to_hf.py"]), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                self.module.main()
        self.assertEqual(error.exception.code, 2)
        self.module.HfApi.assert_not_called()

    def test_cli_passes_namespace_to_both_uploads(self):
        api = self.module.HfApi.return_value
        api.whoami.return_value = {"name": "test-user"}
        with patch.object(sys, "argv", ["upload_to_hf.py", "--namespace", "test-org", "--mode", "all"]), \
             patch.object(self.module, "CHECKPOINTS", {}), \
             patch.object(self.module, "DATASETS", {}), redirect_stdout(io.StringIO()):
            self.module.main()
        destinations = [call.kwargs["repo_id"] for call in api.upload_file.call_args_list]
        self.assertEqual(destinations, ["test-org/StyleShield", "test-org/StyleShield-data"])


if __name__ == "__main__":
    unittest.main()
