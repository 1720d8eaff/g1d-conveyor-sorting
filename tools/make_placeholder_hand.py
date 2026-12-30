"""生成 RH56H1 灵巧手的占位网格：每个零件用它的包围盒代替。

厂家 CAD 没有公开分发许可，所以仓库只带占位网格。它能让仿真启动，但手指外形不准，
不能用来判断抓取是否成功。有 CAD 的人按 README 的说明换回原零件即可。
"""
import json
import struct
from itertools import product
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "g1_move/models"
WHOLE_HAND_COPIES = (MODELS / "meshes", MODELS.parent.parent / "Documents/MuJoCo/models")


def box_triangles(bounds):
    """包围盒 [xmin, ymin, zmin, xmax, ymax, zmax] 的 12 个三角形，法向朝外。"""
    low, high = np.array(bounds[:3]), np.array(bounds[3:])
    corners = np.array([np.where(pick, high, low) for pick in product((0, 1), repeat=3)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [face for a, b, c, d in quads for face in ((a, b, c), (a, c, d))]
    return corners[np.array(faces)]


def write_stl(path, triangles):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    with open(path, "wb") as f:
        f.write(b"RH56H1 placeholder boxes".ljust(80) + struct.pack("<I", len(triangles)))
        for normal, triangle in zip(normals, triangles):
            f.write(struct.pack("<12fH", *normal, *triangle.ravel(), 0))


def main():
    folder = MODELS / "conveyor_rh56h1"
    parts = json.loads((folder / "source_manifest.json").read_text(encoding="utf-8"))["parts"]
    boxes = [box_triangles(part["bounds_mm"]) for part in parts]
    for part, box in zip(parts, boxes):
        write_stl(folder / part["file"], box)
    left = np.concatenate(boxes)
    right = left[:, ::-1] * (1, -1, 1) + (0, -100, 0)      # 右手与左手关于 y = -50 mm 对称
    for target in WHOLE_HAND_COPIES:
        write_stl(target / "rh56h1_left.stl", left)
        write_stl(target / "rh56h1_right.stl", right)


if __name__ == "__main__":
    main()
