"""Shared geometry and observation contract. Distances are metres in torso_link.

Cube yaw is modulo pi/2. A template relates a measured cube centre to a
successful TCP pose; the old AnyGrasp position bias has a different origin.
"""
import collections
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "g1d_color_cubes_v1"
FRAME = "torso_link"
MAX_PACKET_BYTES = 16000


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value, shape=None):
    result = np.asarray(value, dtype=float)
    if (shape is not None and result.shape != shape) or not np.isfinite(result).all():
        raise ValueError("invalid shape or non-finite geometry")
    return result


def yaw_delta(a, b):
    return (a - b + math.pi / 4) % (math.pi / 2) - math.pi / 4


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def qmatrix(q):
    x, y, z, w = finite(q, (4,))
    n = float(np.linalg.norm(q))
    if not 0.99 <= n <= 1.01:
        raise ValueError("TCP quaternion is not normalized")
    x, y, z, w = np.array([x, y, z, w]) / n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def yaw_quaternion_multiply(yaw, q):
    x, y, z, w = finite(q, (4,))
    s, c = math.sin(yaw/2), math.cos(yaw/2)
    return [c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z]


def load_settings(root, *, require_verified=True):
    root = Path(root)
    config = read_json(root / "config/cube_grasp.json")
    geometry = read_json(root / "config/active_geometry.json")
    if config["schema_version"] != 1:
        raise ValueError("unsupported cube config")
    if require_verified and not geometry.get("verified"):
        raise ValueError("table geometry is observation-only and unverified for robot motion")
    for key in ("work_table", "support_table"):
        if key not in geometry:
            continue
        table = geometry[key]
        if table["frame_id"] != FRAME or table["id"] != key:
            raise ValueError(f"expected {key} in torso_link")
        center = finite(table["center_xyz_m"], (3,))
        size = finite(table["size_xyz_m"], (3,))
        if np.any(size <= 0) or abs(center[2]+size[2]/2-float(table["top_z_m"])) > 1e-6:
            raise ValueError(f"inconsistent {key} collision geometry")
        yaw = float(finite(table.get("yaw_rad", 0.), ()))
        if abs(yaw) > math.pi:
            raise ValueError(f"invalid {key} yaw")
    transform = finite(config["T_torso_color_optical"], (4, 4))
    if not np.allclose(transform[3], [0, 0, 0, 1]) or not np.allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("invalid camera extrinsics")
    if np.linalg.det(transform[:3, :3]) < 0:
        raise ValueError("camera extrinsics must be a proper rotation")
    return config, geometry, digest({"config": config, "geometry": geometry})


def validate_cube(cube, config, geometry):
    if cube["color"] not in config["colors"]:
        raise ValueError("unknown color")
    center = finite(cube["center_m"], (3,))
    edge = float(finite(cube["edge_m"], ()))
    finite(cube["yaw_rad"], ())
    low, high = config["perception"]["edge_range_m"]
    if not low <= edge <= high:
        raise ValueError("cube edge outside configured range")
    table = geometry["work_table"]
    # Inscribe the entire rotated footprint, not just the centre, on the table.
    table_yaw = float(table.get("yaw_rad", 0.))
    local_center = rz(-table_yaw) @ (center - finite(table["center_xyz_m"], (3,)))
    relative_yaw = float(cube["yaw_rad"]) - table_yaw
    radius = edge * (abs(math.cos(relative_yaw)) + abs(math.sin(relative_yaw))) / 2
    if any(abs(local_center[i]) + radius > table["size_xyz_m"][i]/2 for i in (0, 1)):
        raise ValueError("cube footprint outside modeled table")
    plane = table.get("plane_abc")
    table_z = (float(np.dot(finite(plane, (3,)), np.r_[center[:2], 1]))
               if plane is not None else table["top_z_m"])
    if abs(center[2] - edge/2 - table_z) > config["perception"]["table_height_tolerance_m"]:
        raise ValueError("cube/table height inconsistent")
    return cube


def decode_packet(raw, config, geometry, expected_digest, now):
    if len(raw) > MAX_PACKET_BYTES:
        raise ValueError("oversized observation")
    packet = json.loads(raw)
    if packet.get("schema") != SCHEMA or packet.get("frame_id") != FRAME:
        raise ValueError("observation schema/frame mismatch")
    if packet.get("settings_sha256") != expected_digest:
        raise ValueError("board/laptop settings differ")
    age = now - float(finite(packet["capture_unix_s"], ()))
    if not -config["tracking"]["future_tolerance_s"] <= age <= config["tracking"]["max_age_s"]:
        raise ValueError("stale observation or unsynchronized clocks")
    if not isinstance(packet["session"], str) or not 1 <= len(packet["session"]) <= 80:
        raise ValueError("invalid camera session")
    if type(packet["seq"]) is not int or packet["seq"] < 0:
        raise ValueError("invalid frame sequence")
    if not isinstance(packet["rejected"], dict) or not isinstance(packet["cubes"], list):
        raise ValueError("invalid observation collections")
    if len(packet["cubes"]) > len(config["colors"]):
        raise ValueError("too many cubes")
    colors = [validate_cube(c, config, geometry)["color"] for c in packet["cubes"]]
    if len(set(colors)) != len(colors) or set(colors) & set(packet["rejected"]):
        raise ValueError("ambiguous duplicate color")
    return packet


class StableScene:
    """Require a consecutive, fresh, stationary window of the ENTIRE scene."""
    def __init__(self, config):
        self.config = config
        self.samples = collections.deque(maxlen=config["tracking"]["sample_count"])
        self.last_key = None
        self.target_color = None

    def select_color(self, color):
        if color not in self.config["colors"]:
            raise ValueError("requested color is not configured")
        self.target_color = color
        self.reset()

    def reset(self):
        self.samples.clear()

    def push(self, packet, monotonic):
        key = (packet["session"], packet["seq"])
        if self.last_key and key[0] == self.last_key[0] and key[1] <= self.last_key[1]:
            return False  # repeated/reordered frames cannot create stability
        if self.samples:
            previous, received = self.samples[-1]
            if (key[0] != previous["session"] or
                monotonic - received > self.config["tracking"]["max_gap_s"] or
                packet["capture_unix_s"] <= previous["capture_unix_s"] or
                {c["color"] for c in packet["cubes"]} != {c["color"] for c in previous["cubes"]}):
                self.reset()
        self.last_key = key
        # A brightly colored background can generate fragments in another
        # color class. The operator has cleared the table except for the
        # requested, separated cube(s); only uncertainty about the requested
        # color blocks that observation. Other accepted cubes still remain in
        # the frozen scene and collision model.
        ambiguous_target = (bool(packet["rejected"]) if self.target_color is None
                            else self.target_color in packet["rejected"])
        if ambiguous_target or not packet["cubes"]:
            self.reset()
            return False
        self.samples.append((copy.deepcopy(packet), monotonic))
        return True

    def snapshot(self, color, monotonic):
        cfg = self.config["tracking"]
        if len(self.samples) < self.samples.maxlen or monotonic-self.samples[-1][1] > cfg["max_age_s"]:
            raise ValueError("waiting for fresh consecutive cube observations")
        if self.samples[-1][1]-self.samples[0][1] < cfg["min_window_s"]:
            raise ValueError("observation window too short")
        result = copy.deepcopy(self.samples[-1][0])
        if color not in {c["color"] for c in result["cubes"]}:
            raise ValueError("requested color absent")
        for cube in result["cubes"]:
            history = [next(c for c in p["cubes"] if c["color"] == cube["color"]) for p, _ in self.samples]
            positions = np.array([c["center_m"] for c in history])
            edges = np.array([c["edge_m"] for c in history])
            angles = np.array([c["yaw_rad"] for c in history])
            yaw = math.atan2(np.sin(4*angles).mean(), np.cos(4*angles).mean()) / 4
            # Peak-to-peak movement prevents a slow drift hiding in an average.
            spread = float(np.max(np.linalg.norm(positions[:, None]-positions[None, :], axis=-1)))
            yaw_spread = max(abs(yaw_delta(a, yaw)) for a in angles)
            if spread > cfg["position_spread_m"] or yaw_spread > cfg["yaw_spread_rad"] or np.ptp(edges) > cfg["edge_spread_m"]:
                raise ValueError("cube scene not stable")
            cube.update(center_m=np.median(positions, axis=0).tolist(),
                        edge_m=float(np.median(edges)), yaw_rad=yaw,
                        position_spread_m=spread, yaw_spread_rad=yaw_spread)
        result["sample_count"] = len(self.samples)
        result["selected_color"] = color
        return result


def compare_scenes(frozen, current, config):
    before = {c["color"]: c for c in frozen["cubes"]}
    after = {c["color"]: c for c in current["cubes"]}
    if before.keys() != after.keys() or frozen["selected_color"] != current["selected_color"]:
        raise ValueError("scene membership or target color changed; replan")
    cfg = config["tracking"]
    for color, cube in before.items():
        other = after[color]
        if (np.linalg.norm(finite(cube["center_m"])-finite(other["center_m"])) > cfg["execute_position_change_m"] or
            abs(yaw_delta(cube["yaw_rad"], other["yaw_rad"])) > cfg["execute_yaw_change_rad"] or
            abs(cube["edge_m"]-other["edge_m"]) > cfg["edge_spread_m"]):
            raise ValueError(f"{color} cube moved/changed; replan")


def create_template(cube, tcp_position, tcp_quaternion, settings_sha256, provenance):
    qmatrix(tcp_quaternion)
    offset = rz(-cube["yaw_rad"]) @ (finite(tcp_position, (3,))-finite(cube["center_m"], (3,)))
    if np.linalg.norm(offset) > 0.20:
        raise ValueError("TCP too far from cube to register a grasp")
    return {"schema": "g1d_cube_tcp_template_v1", "frame_id": FRAME,
            "tcp_link": "left_grasp_tcp", "status": "captured_unreviewed",
            "settings_sha256": settings_sha256, "reference_cube": cube,
            "tcp_in_cube_m": offset.tolist(),
            "reference_tcp_quaternion_xyzw": list(tcp_quaternion),
            "provenance": provenance}


def candidates(cube, template, settings_sha256, config):
    if (template.get("schema") != "g1d_cube_tcp_template_v1" or
        template.get("status") != "operator_verified" or
        template.get("frame_id") != FRAME or template.get("tcp_link") != "left_grasp_tcp" or
        template.get("settings_sha256") != settings_sha256):
        raise ValueError("missing, unreviewed or incompatible cube/TCP template")
    if abs(cube["edge_m"]-template["reference_cube"]["edge_m"]) > config["grasp"]["template_size_tolerance_m"]:
        raise ValueError("cube size differs from the registered template")
    q = template["reference_tcp_quaternion_xyzw"]
    qmatrix(q)
    offset = finite(template["tcp_in_cube_m"], (3,))
    if np.linalg.norm(offset) > .20:
        raise ValueError("invalid template TCP offset")
    result = []
    for branch in range(4):
        yaw = cube["yaw_rad"] + branch*math.pi/2
        delta = (yaw-template["reference_cube"]["yaw_rad"]+math.pi) % (2*math.pi)-math.pi
        result.append({"branch": branch, "rotation_from_reference_rad": delta,
                       "position_m": (finite(cube["center_m"])+rz(yaw)@offset).tolist(),
                       "quaternion_xyzw": yaw_quaternion_multiply(delta, q)})
    return sorted(result, key=lambda c: abs(c["rotation_from_reference_rad"]))


def check_hand_width(edge, config):
    cfg = config["grasp"]
    if not cfg["width_min_m"] <= edge <= cfg["width_max_m"]:
        raise ValueError("observed width outside inherited hand mapping")
    if edge + cfg["preopen_clearance_m"] > cfg["inherited_preopen_m"]:
        raise ValueError("width needs a larger PREOPEN than the inherited 70 mm command; review hand mapping")
    return float(edge)
