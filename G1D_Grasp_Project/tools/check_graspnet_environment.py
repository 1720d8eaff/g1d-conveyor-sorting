#!/usr/bin/env python3
"""Test compiled operators and official example parsing WITHOUT pretrained weights."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path,default=Path.home()/".local/share/g1d-graspnet")
    args=parser.parse_args()
    repo=args.runtime/"graspnet-baseline"
    for sub in ("models","dataset","utils",""):
        sys.path.insert(0,str(repo/sub))
    import numpy as np
    import torch
    from PIL import Image
    from scipy.io import loadmat
    from graspnet import GraspNet, pred_decode
    from knn.knn_modules import knn
    from data_utils import CameraInfo, create_point_cloud_from_depth_image
    from graspnet_offline.data import deproject
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    sample=repo/"doc/example_data"
    depth=np.asarray(Image.open(sample/"depth.png"))
    meta=loadmat(sample/"meta.mat")
    k=meta['intrinsic_matrix']; factor=float(meta['factor_depth'].squeeze())
    official_cloud=create_point_cloud_from_depth_image(depth,CameraInfo(depth.shape[1],depth.shape[0],
        k[0,0],k[1,1],k[0,2],k[1,2],factor),organized=True)
    converted=deproject(depth,dict(fx=k[0,0],fy=k[1,1],ppx=k[0,2],ppy=k[1,2]),1/factor)
    np.testing.assert_allclose(converted,official_cloud,atol=2e-6,rtol=1e-6)
    mask=np.asarray(Image.open(sample/"workspace_mask.png"))>0
    points=converted[mask & (depth>0)]
    idx=np.random.default_rng(0).choice(len(points),20000,replace=False)
    inputs={"point_clouds":torch.from_numpy(points[idx][None].astype(np.float32)).cuda()}
    model=GraspNet(input_feature_dim=0,num_view=300,num_angle=12,num_depth=4,
        cylinder_radius=.05,hmin=-.02,hmax_list=[.01,.02,.03,.04],is_training=False).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    with torch.no_grad():
        outputs=model(inputs)
        decoded=pred_decode(outputs)[0]
    torch.cuda.synchronize()
    if decoded.ndim != 2 or decoded.shape[1] != 17 or not torch.isfinite(decoded).all():
        raise RuntimeError("operator smoke test produced invalid tensor")
    ref=torch.tensor([[[0.,1.,2.],[0.,0.,0.],[0.,0.,0.]]],device='cuda')
    query=torch.tensor([[[.9],[0.],[0.]]],device='cuda')
    assert int(knn(ref,query,1).item()) == 2  # official extension returns 1-based indices
    report=dict(status="passed",pretrained_weights_loaded=False,grasp_quality_evaluated=False,
        test="official sample deprojection and random-parameter CUDA forward-pass smoke test",
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        input_points=20000,forward_pass_s=time.perf_counter()-started,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.runtime/"environment-smoke.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
