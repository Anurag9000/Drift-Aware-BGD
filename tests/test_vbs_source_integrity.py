"""Selected Li et al. (2021) VBS authors' files must stay byte identical."""
from pathlib import Path
import importlib.util


def _source():
    path=Path(__file__).resolve().parents[1]/"scripts"/"verify_vbs_integrity.py"
    spec=importlib.util.spec_from_file_location("_vbs_integrity",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_selected_pinned_author_blobs_match():
    mod=_source()
    verdict=mod.verify()
    assert verdict["valid"],verdict
    assert verdict["matched_files"]==verdict["expected_files"]==17
    assert verdict["revision"]=="e48456d852b51594a053ae5d7ed59684cb0f8eaf"


def test_tampering_original_vbs_source_is_detected(tmp_path):
    mod=_source()
    (tmp_path/"toy_example").mkdir()
    (tmp_path/"toy_example"/"variational_beam_search.py").write_text("tampered")
    result=mod.verify(tmp_path)
    assert not result["valid"]
    assert any(item["path"]=="toy_example/variational_beam_search.py"
               for item in result["mismatches"])
