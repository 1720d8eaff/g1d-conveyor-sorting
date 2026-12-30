"""Source archives must retain route entry points without local license files."""
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def test_source_bundle_excludes_private_anygrasp_license(tmp_path):
    root = tmp_path / "project"
    script = root / "tools/package_cube_bundle.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "tools/package_cube_bundle.py", script)
    files = {
        "VERSION": "0.3.14\n",
        "CUBE_VERSION": "0.2.1\n",
        "tracks/current/run": "current entry\n",
        "tracks/predecessor_anygrasp/run": "predecessor entry\n",
        "tracks/predecessor_anygrasp/license-notes.md": "public setup notes\n",
        "tracks/predecessor_anygrasp/license/license.lic": "SYNTHETIC LICENSE\n",
        "tracks/predecessor_anygrasp/license/licenseCfg.json": "{}\n",
        "tracks/predecessor_anygrasp/license/nested/private.bin": "synthetic private data\n",
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    output = tmp_path / "source.tar.gz"
    subprocess.run([sys.executable, str(script), "--output", str(output)],
                   check=True, capture_output=True, text=True)

    with tarfile.open(output, "r:gz") as archive:
        names = set(archive.getnames())
        assert "G1D_Grasp_Project/tracks/current/run" in names
        assert "G1D_Grasp_Project/tracks/predecessor_anygrasp/run" in names
        assert "G1D_Grasp_Project/tracks/predecessor_anygrasp/license-notes.md" in names
        assert not any(name.startswith("G1D_Grasp_Project/tracks/predecessor_anygrasp/license/")
                       for name in names)
        manifest = archive.extractfile("G1D_Grasp_Project/CUBE_BUNDLE.sha256").read().decode()
        assert "tracks/predecessor_anygrasp/license/" not in manifest
