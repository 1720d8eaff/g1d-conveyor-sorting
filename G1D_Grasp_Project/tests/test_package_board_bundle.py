"""The board transfer includes its entry points but no local runtime artifacts."""
import importlib.util
import json
from pathlib import Path
import tarfile


def test_board_bundle_keeps_routes_and_lists_members_without_hashing(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools/package_board_bundle.py"
    spec = importlib.util.spec_from_file_location("board_packager", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "source"
    contents = {
        "VERSION": "0.3.14\n",
        "tracks/predecessor_anygrasp/board-start": "#!/bin/sh\n",
        "onboard/vision/client.py": "print('client')\n",
        "onboard/vision/__pycache__/client.pyc": "cache",
        "onboard/vision/best.pt": "external weight",
        "tracks/predecessor_anygrasp/license/license.lic": "private license",
    }
    for relative, content in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    output = tmp_path / "board.tar.gz"
    module.build_bundle(root, output, include=("VERSION", "tracks", "onboard"))
    with tarfile.open(output) as archive:
        names = archive.getnames()
        assert "G1D_Grasp_Project/tracks/predecessor_anygrasp/board-start" in names
        assert "G1D_Grasp_Project/onboard/vision/client.py" in names
        assert not any("license/" in name or "__pycache__" in name or name.endswith(".pt") for name in names)
        manifest = json.load(archive.extractfile("G1D_Grasp_Project/BOARD_BUNDLE.json"))
        assert manifest["execution_allowed"] is False
        assert {item["path"] for item in manifest["files"]} == {
            "VERSION", "tracks/predecessor_anygrasp/board-start", "onboard/vision/client.py"}
        assert all(set(item) == {"path", "bytes"} for item in manifest["files"])
    assert not output.with_suffix(".gz.sha256").exists()


def test_board_bundle_refuses_existing_output_before_writing(tmp_path):
    import runpy
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/package_board_bundle.py"))
    output = tmp_path / "existing.tar.gz"
    output.write_text("keep existing")
    import pytest
    with pytest.raises(FileExistsError):
        module["build_bundle"](tmp_path, output, include=())
    assert output.read_text() == "keep existing"
