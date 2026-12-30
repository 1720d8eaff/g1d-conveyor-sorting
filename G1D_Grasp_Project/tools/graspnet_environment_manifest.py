#!/usr/bin/env python3
"""Fingerprint tracked upstream source and installed environment, excluding build products."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def fingerprint(repo):
    names = subprocess.check_output(["git","-C",str(repo),"ls-files","-z"]).decode().split("\0")
    h = hashlib.sha256()
    for name in sorted(n for n in names if n):
        h.update(name.encode()+b"\0")
        h.update((repo/name).read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path,required=True)
    args=parser.parse_args()
    result={"schema_version":1,"sources":{}}
    for name in ("graspnet-baseline","graspnetAPI"):
        repo=args.runtime/name
        result["sources"][name]={
            "commit":subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
            "tracked_files_sha256":fingerprint(repo),
            "diff":subprocess.check_output(["git","-C",str(repo),"diff"],text=True)}
    result["environment_freeze_sha256"]=hashlib.sha256((args.runtime/"environment.freeze.txt").read_bytes()).hexdigest()
    (args.runtime/"environment.lock.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
