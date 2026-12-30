#!/usr/bin/env python3
"""Generate a synthetic geometry report, explicitly NOT a real calibration."""
import datetime as dt
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from cube_grasp.core import load_settings, rz, yaw_delta
from cube_grasp.perception import fit_cube


def main():
    cfg,geometry,settings_hash=load_settings(ROOT, require_verified=False)
    run=ROOT/"runs"/("cube-demo-"+dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(parents=True)
    report={"data_source":"SYNTHETIC_ONLY_NOT_PHYSICAL_VALIDATION", "settings_sha256":settings_hash,"cases":[]}
    for color,edge,yaw,y in [("red",.05,.15,.16),("blue",.06,-.36,0),("yellow",.065,.58,-.16)]:
        xx,yy=np.meshgrid(np.linspace(-edge/2,edge/2,35),np.linspace(-edge/2,edge/2,35))
        cloud=np.c_[xx.ravel(),yy.ravel(),np.zeros(xx.size)]@rz(yaw).T+[.45,y,-.12+edge]
        cloud+=np.random.default_rng(23).normal(0,.0003,cloud.shape)
        cube=fit_cube(cloud,color,cfg,geometry)
        report["cases"].append({"truth":{"edge_m":edge,"yaw_rad":yaw,"center_m":[.45,y,-.12+edge/2]},
                                "estimated":cube,"yaw_error_rad":abs(yaw_delta(cube["yaw_rad"],yaw))})
    path=run/"synthetic_report.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(f"SYNTHETIC REPORT: {path}")


if __name__=="__main__":
    main()
