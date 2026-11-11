"""A cloned repo must contain unchanged official FOO-VB source files."""
import importlib.util
from pathlib import Path


def verifier():
    filename = (Path(__file__).resolve().parents[1]/
                "scripts"/"verify_foo_vb_integrity.py")
    spec = importlib.util.spec_from_file_location("foo_integrity", filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pinned_multivariate_foo_vb_source_matches_git_blob_shas():
    result = verifier().verify()
    assert result["valid"], result
    assert result["matched_files"] == 5


def test_tampered_foo_vb_source_is_rejected(tmp_path):
    (tmp_path/"main.py").write_text("corrupted")
    result = verifier().verify(tmp_path)
    assert not result["valid"]
    assert any(x["path"] == "main.py" for x in result["mismatches"])
