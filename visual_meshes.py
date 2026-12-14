"""Optional OSMesa acceleration. Only simplify non-colliding robot visuals."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def low_detail(path):
    import fast_simplification

    stl = np.dtype([("normal", "<3f4"), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    source = np.fromfile(path, dtype=stl, offset=84)
    if len(source) < 1500:
        return path.read_bytes()
    points, indices = np.unique(source["points"].reshape(-1, 3).round(6), axis=0, return_inverse=True)
    vertices, faces = fast_simplification.simplify(
        points.astype(np.float64), indices.reshape(-1, 3).astype(np.int32), target_count=1500, agg=9
    )
    out = np.zeros(len(faces), dtype=stl)
    out["points"] = vertices[faces]
    return bytes(80) + len(faces).to_bytes(4, "little") + out.tobytes()


def assets():
    root = Path(__file__).parent / "scene" / "assets" / "so101"
    xml = ET.parse(root / "arm.xml")
    # MuJoCo infers inertia from the geoms of bodies without an inertial
    # element. The 12 g camera mount is such a body. Keep it unchanged.
    eligible = {
        geom
        for body in xml.iter("body")
        if body.find("inertial") is not None
        for geom in body.findall("geom")
        if geom.get("class") == "visual" and geom.get("mesh") and geom.get("mass") is None
    }
    meshes = {g.get("mesh") for g in eligible}
    meshes.difference_update(g.get("mesh") for g in xml.iter("geom") if g not in eligible)
    cache = Path(".cache/visual2")
    cache.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in sorted(meshes):
        path = cache / f"{name}.stl"
        if not path.exists():
            path.write_bytes(low_detail(root / "meshes" / path.name))
        files[path.name] = path.read_bytes()
    return files


if __name__ == "__main__":
    print(len(assets()), "visual meshes")
