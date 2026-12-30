#!/usr/bin/env python3
"""Build a self-contained cube-mode source bundle, without deploying anything."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    version=(ROOT/"VERSION").read_text().strip()
    cube_version=(ROOT/"CUBE_VERSION").read_text().strip()
    output=args.output or ROOT/"dist"/f"G1D_Grasp_Project_{version}_cube_{cube_version}_source.tar.gz"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing bundle: {output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    excluded={".git","__pycache__",".pytest_cache","runs","dist"}
    files=sorted(p for p in ROOT.rglob("*") if p.is_file() and
                 not set(p.relative_to(ROOT).parts)&excluded and
                 p.relative_to(ROOT).parts[:3] != ("tracks", "predecessor_anygrasp", "license") and
                 p.name!="MANIFEST.sha256" and p.suffix not in (".pyc",".log",".tmp"))
    manifest=[]
    with tarfile.open(output,"w:gz",format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            relative=path.relative_to(ROOT).as_posix()
            manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}")
            archive.add(path,arcname="G1D_Grasp_Project/"+relative,recursive=False)
        content=("\n".join(manifest)+"\n").encode()
        info=tarfile.TarInfo("G1D_Grasp_Project/CUBE_BUNDLE.sha256")
        info.size=len(content);info.mode=0o644
        archive.addfile(info,io.BytesIO(content))
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix+".sha256").write_text(f"{digest}  {output.name}\n")
    print(f"WROTE {output}\nFILES {len(files)}\nSHA256 {digest}")


if __name__=="__main__":
    main()
