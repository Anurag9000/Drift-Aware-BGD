"""Source snapshot integrity is an executable invariant, not a documentation claim."""
import importlib.util
from pathlib import Path
from drift_aware_bgd.upstream_adapter import original_bgd_class


def _module():
    path = Path(__file__).resolve().parents[1]/"scripts"/"verify_upstream_integrity.py"
    spec = importlib.util.spec_from_file_location("verify_bgd_upstream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_pinned_nonmetadata_original_files_match_git_blob_shas():
    module = _module()
    result = module.verify()
    assert result["valid"], result
    assert result["matched"] == 23
    assert result["revision"] == "275cab5dfd653d45863ba86fd547dec8d3e4f272"


def test_tampered_original_blob_is_detected(tmp_path):
    module = _module()
    test_dir = tmp_path/"upstream"
    (test_dir/"optimizers_lib").mkdir(parents=True)
    (test_dir/"optimizers_lib"/"bgd_optimizer.py").write_text("corrupted")
    result = module.verify(test_dir)
    assert not result["valid"]
    assert any(item["path"] == "optimizers_lib/bgd_optimizer.py"
               for item in result["mismatched"])


def test_genuine_original_bgd_still_loads():
    assert original_bgd_class().__name__ == "BGD"
