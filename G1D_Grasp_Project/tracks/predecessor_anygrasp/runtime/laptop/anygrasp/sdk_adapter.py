"""Bridge the licensed 2026 detector API and the legacy AnyGrasp API.

This module only adapts SDK calls; importing it does not load a model, create
sockets, or import gsnet. The caller supplies its already selected SDK module.
"""

import copy
from pathlib import Path

import numpy as np


class AnyGraspSDKAdapter:
    def __init__(self, sdk, config, *, log=print):
        checkpoint = Path(config.checkpoint_path).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"AnyGrasp checkpoint not found: {checkpoint}")

        cfg = copy.copy(config)
        cfg.checkpoint_path = str(checkpoint)
        self.modern = callable(getattr(sdk, "create_detector", None))
        if self.modern:
            width = float(cfg.max_gripper_width)
            if not np.isfinite(width) or width <= 0:
                raise ValueError("max_gripper_width must be a positive finite value")
            if width > .10:
                cfg.max_gripper_width = .10
                log(f"AnyGrasp create_detector: max_gripper_width limited from "
                    f"{width:.2f} m to 0.10 m (SDK maximum).")
            log("AnyGrasp create_detector API: colors are visualization only; "
                "voxel_size is not configurable in this API. Workspace limits "
                "use region_steering on the supplied ROI; no extra object mask "
                "is applied. Preprocessing is not identical to the legacy SDK.")
            try:
                self.detector = sdk.create_detector(cfg)
            except Exception as exc:
                raise RuntimeError(f"AnyGrasp create_detector initialization failed: {exc}") from exc
            if self.detector is None:
                raise RuntimeError(
                    "AnyGrasp license validation failed: create_detector returned None; "
                    "server startup stopped before binding."
                )
        else:
            legacy = getattr(sdk, "AnyGrasp", None)
            if not callable(legacy):
                raise RuntimeError("Unsupported AnyGrasp SDK: no create_detector or AnyGrasp API")
            log("AnyGrasp legacy API: loading AnyGrasp.load_net().")
            try:
                self.detector = legacy(cfg)
                loaded = self.detector.load_net()
            except Exception as exc:
                raise RuntimeError(f"AnyGrasp legacy initialization failed: {exc}") from exc
            if loaded is False:
                raise RuntimeError("AnyGrasp legacy model/license initialization was refused")

    def get_grasp(self, points, colors=None, *, lims=None, voxel_size=.004,
                  apply_object_mask=False, dense_grasp=False, collision_detection=True):
        points = np.ascontiguousarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be a finite (N, 3) array in meters")

        if colors is None:
            colors = np.ones_like(points)
        else:
            colors = np.ascontiguousarray(colors, dtype=np.float32)
            if (colors.shape != points.shape or not np.isfinite(colors).all()
                    or np.any(colors < 0) or np.any(colors > 1)):
                raise ValueError("colors must match points with finite RGB values in [0, 1]")

        region = None
        if lims is not None:
            limits = np.asarray(lims, dtype=np.float32)
            if (limits.shape != (6,) or not np.isfinite(limits).all()
                    or np.any(limits[::2] > limits[1::2])):
                raise ValueError("lims must contain six finite ordered workspace bounds")
            region = np.all((points >= limits[::2]) & (points <= limits[1::2]), axis=1)

        if self.modern and apply_object_mask:
            raise ValueError("apply_object_mask=True is unsupported by create_detector; supply an ROI")
        # The new SDK treats an all-false mask as steering disabled. Never let
        # an empty desired workspace accidentally request grasps on the full cloud.
        if len(points) == 0 or (region is not None and not region.any()):
            return None

        if self.modern:
            # Keep the full input cloud for collision filtering. The supplied
            # ROI and workspace mask select where grasps are desired. The new
            # API has no voxel_size/colors/apply_object_mask inference options.
            return self.detector.get_grasp(points, {
                "region_steering": region,
                "dense_grasp": dense_grasp,
                "collision_detection": collision_detection,
            })

        grasps, _cloud = self.detector.get_grasp(
            points, colors, lims=lims, voxel_size=voxel_size,
            apply_object_mask=apply_object_mask, dense_grasp=dense_grasp,
            collision_detection=collision_detection,
        )
        return grasps
