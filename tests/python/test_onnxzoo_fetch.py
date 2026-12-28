"""How frontends/onnxzoo/export.py finds and checks the files models.toml pins, what makes an export out of date, how it
fails, and which changes run its tests. Nothing is downloaded: no network and no package needed."""
import contextlib
import hashlib
import importlib.util
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "onnxzoo" / "export.py"
sys.path[:0] = [str(REPO / "frontends" / "onnxzoo"), str(REPO / "frontends" / "common")]
import export  # noqa: E402
import frontends  # noqa: E402
import manifest  # noqa: E402

DATA = b"a model"
MODEL = types.SimpleNamespace(name="tiny", url="https://huggingface.co/owner/repo/resolve/abc/dir/tiny-1.onnx",
                              revision="abc", sha256=hashlib.sha256(DATA).hexdigest(), inputs=None)


def changed(**fields):
    """MODEL with other fields."""
    return types.SimpleNamespace(**{**vars(MODEL), **fields})


class Fetch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.file = self.root / "onnxzoo" / f"{MODEL.sha256[:16]}.onnx"
        self.downloads = 0

    def fetch(self, data=DATA, model=MODEL):
        def download(model, directory):
            self.downloads += 1
            path = pathlib.Path(directory) / "dir" / "tiny-1.onnx"  # the hub's client keeps the repository's folders
            path.parent.mkdir()
            path.write_bytes(data)
            return path

        return export.fetch(model, self.root, download)

    def test_downloads_once(self):
        self.assertEqual(self.fetch(), self.file)
        self.assertEqual(self.file.read_bytes(), DATA)
        self.assertEqual(self.fetch(b"not used"), self.file)
        self.assertEqual(self.downloads, 1)
        self.assertEqual(list(self.file.parent.iterdir()), [self.file])  # the temporary directory is gone

    def test_refuses_a_download_with_another_checksum(self):
        with self.assertRaisesRegex(ValueError, f"file at {MODEL.url} has .*, not {MODEL.sha256} as in models.toml: "
                                                "check"):
            self.fetch(b"something else")
        self.assertEqual(list(self.file.parent.iterdir()), [])

    def test_refuses_a_kept_file_with_another_checksum(self):
        self.fetch()
        self.file.write_bytes(DATA + b" that changed")
        with self.assertRaisesRegex(ValueError, "delete it to fetch it again"):
            self.fetch()
        self.assertEqual(self.downloads, 1)

    def test_an_entry_pinned_to_another_file_of_the_same_name(self):
        """The old file, which a restored cache may hold, is not in the way of the new one."""
        self.fetch()
        new = self.fetch(b"new", changed(sha256=hashlib.sha256(b"new").hexdigest()))
        self.assertEqual((new.read_bytes(), self.file.read_bytes()), (b"new", DATA))

    def test_an_entry_with_another_name(self):
        """The key of CI's cache has only the checksums, so a file must not depend on more."""
        self.fetch()
        renamed = changed(name="small", url="https://huggingface.co/owner/repo/resolve/abc/small.onnx")
        self.assertEqual(self.fetch(b"not used", renamed), self.file)
        self.assertEqual(self.downloads, 1)


class Hub(unittest.TestCase):
    def test_what_the_hub_is_asked_for(self):
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = mock.Mock(return_value="/d/dir/tiny-1.onnx")
        with mock.patch.dict(sys.modules, huggingface_hub=hub):
            self.assertEqual(export.hub_download(MODEL, "/d"), pathlib.Path("/d/dir/tiny-1.onnx"))
        hub.hf_hub_download.assert_called_once_with("owner/repo", "dir/tiny-1.onnx", revision="abc", local_dir="/d")

    def test_the_url_must_name_the_revision(self):
        for url in (MODEL.url.replace("abc", "main"), MODEL.url.replace("huggingface.co", "example.org")):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "REPOSITORY/resolve/abc/PATH"):
                export.hub_file(changed(url=url))


class Main(unittest.TestCase):
    """main(), stopped where it looks for a current export or fetches the file."""

    def run_main(self, *args, current=True, env=None, model=MODEL, error=ValueError("no network")):
        """What main() writes to stderr if it fails, or None. self.is_current and self.fetch record its calls."""
        self.is_current, self.fetch = mock.Mock(return_value=current), mock.Mock(side_effect=error)
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["export.py", "--model", "tiny", "--out", "unused", *args]), \
                mock.patch.object(manifest, "load", lambda: {"onnxzoo": [model]}), \
                mock.patch.object(export.artifacts, "is_current", self.is_current), \
                mock.patch.object(export, "fetch", self.fetch), mock.patch.dict(os.environ, env or {}), \
                contextlib.redirect_stderr(err):
            try:
                export.main()
            except SystemExit as e:
                self.assertTrue(e.code)
                return err.getvalue()

    def key(self, *args, **kwargs):
        self.assertIsNone(self.run_main(*args, **kwargs))
        self.fetch.assert_not_called()  # a current export does not need its file
        return self.is_current.call_args.args[2]

    def test_what_makes_an_export_out_of_date(self):
        key = self.key()
        self.assertEqual(self.key(model=changed(url="https://example.org/tiny-1.onnx", revision="def")), key)
        for args, model in (((), changed(sha256="0" * 64)), ((), changed(inputs=[{"name": "x", "low": 1}])),
                            (("--seed", "1"), MODEL), (("--opset", "19"), MODEL)):
            with self.subTest(args=args, model=model):
                self.assertNotEqual(self.key(*args, model=model), key)
        with mock.patch.object(export.artifacts, "cache_key", return_value="key") as cache_key:
            self.key()
        self.assertEqual({path.name for path in cache_key.call_args.args[0]},
                         {"export.py", "import_onnx.py", "artifacts.py"})
        self.assertLessEqual({"torch-mlir", "onnx", "onnxruntime", "numpy"},
                             set(cache_key.call_args.kwargs["packages"]))

    def test_where_files_are_kept_and_how_an_error_is_reported(self):
        self.assertRegex(self.run_main(current=False, env={"DHIR_DOWNLOADS": "/downloads"}),
                         r"^export\.py: error: ValueError: no network\nTraceback ")
        self.fetch.assert_called_once_with(MODEL, "/downloads")

    def test_a_failed_pass_names_the_op(self):
        """The `error:` line has the first diagnostic, not torch-mlir's headline; the traceback follows."""
        error = RuntimeError("Lowering Torch Backend IR failed with the following diagnostics:\n\n"
                             "error: unknown: failed to legalize operation 'torch.operator'\nnote: unknown: see")
        first, *rest = self.run_main(current=False, error=error).splitlines()
        self.assertEqual(first, "export.py: error: RuntimeError: failed to legalize operation 'torch.operator'")
        self.assertIn("Traceback (most recent call last):", rest)

    def test_an_unusable_registry(self):
        with mock.patch.object(manifest, "load", side_effect=frontends.RegistryError("x: unknown field")), \
                mock.patch.object(sys, "argv", ["export.py", "--model", "tiny", "--out", "unused"]), \
                self.assertRaisesRegex(SystemExit, "^export.py: error: x: unknown field$"):
            export.main()


class Manifest(unittest.TestCase):
    def test_a_change_of_the_importer_runs_the_tier_4_tests(self):
        heavy = manifest.changed_frontends(frontends.discover(), ["frontends/onnx/import_onnx.py"])
        self.assertEqual(heavy, {"onnx", "onnxzoo"})

    def test_every_url_is_pinned_to_its_revision(self):
        for m in manifest.load()["onnxzoo"]:
            with self.subTest(model=m.name):
                export.hub_file(m)  # raises if the url does not name the revision
                self.assertRegex(m.revision, r"^[0-9a-f]{40}$")

    def test_folded_models_exist(self):
        """A renamed model must not lose its constant folding (FOLD_CONSTANTS of frontends/onnx/export.py) unnoticed."""
        spec = importlib.util.spec_from_file_location("onnx_export", REPO / "frontends" / "onnx" / "export.py")
        onnx_export = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(onnx_export)
        self.assertLessEqual(set(onnx_export.FOLD_CONSTANTS), {m.model for m in manifest.load()["onnx"]})

    def test_unknown_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, SCRIPT, "--model", "nothing", "--out", tmp], capture_output=True,
                               text=True, timeout=60)
        self.assertEqual(r.returncode, 1)
        known = ", ".join(m.name for m in manifest.load()["onnxzoo"])
        self.assertIn(f"export.py: error: unknown model 'nothing'; known: {known}\n", r.stderr)


if __name__ == "__main__":
    unittest.main()
