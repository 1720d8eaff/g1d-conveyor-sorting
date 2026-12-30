#!/usr/bin/env python3
"""Register a manually obtained official checkpoint; never download weights."""
import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspnet_offline.data import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path.home()/".local/share/g1d-graspnet")
    args = parser.parse_args()
    source = args.checkpoint.resolve(strict=True)
    if source.stat().st_size < 1000000:
        raise ValueError("file too small; may be a download error page instead of weights")
    lock = json.loads((ROOT/"config/graspnet_offline.lock.json").read_text())
    old_lock = args.runtime/"checkpoint.lock.json"
    digest = sha256(source)
    if old_lock.exists() and json.loads(old_lock.read_text())["sha256"] != digest:
        raise ValueError("a different checkpoint is already locked; use a separate runtime directory")
    # Restricted deserialization and strict state-dict matching before registering.
    import torch
    repo = args.runtime/"graspnet-baseline"
    for sub in ("models", "utils", ""):
        sys.path.insert(0, str(repo/sub))
    from graspnet import GraspNet
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
        cylinder_radius=.05, hmin=-.02, hmax_list=[.01,.02,.03,.04], is_training=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for tensor in model.state_dict().values():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError("checkpoint contains nonfinite parameters")
    destination = args.runtime/lock["checkpoint_name"]
    if source != destination.resolve():
        temporary = destination.with_suffix(".pending")
        shutil.copyfile(source, temporary)
        if sha256(temporary) != digest:
            raise ValueError("checkpoint copy checksum mismatch")
        temporary.replace(destination)
    record = dict(schema_version=1, sha256=digest, size_bytes=source.stat().st_size,
        supplied_path=str(source), expected_official_source=lock["checkpoint_source"],
        provenance="user-supplied official download; source not independently authenticated",
        state_dict_strict_match=True, registered_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    old_lock.write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
