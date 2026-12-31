"""Small software-rendered RGB cameras. No changes to dynamics or camera extrinsics."""

import mujoco
import numpy as np

from sim import SCENE_PATH, Sim
from visual_meshes import assets


def compact():
    stl = np.dtype([("n", "<3f4"), ("v", "<f4", (3, 3)), ("a", "<u2")])
    result = {}
    for key, raw in assets().items():
        xyz = np.frombuffer(raw, dtype=stl, offset=84)["v"].reshape(-1, 3)
        # Cluster vertices of visual-only meshes. Keep the small gripper more detailed.
        step = 0.003 if "jaw" in key or "follower" in key else 0.006
        _, i = np.unique((xyz / step).round(), axis=0, return_inverse=True)
        i = i.flatten()
        coords = np.stack([np.bincount(i, w) / np.bincount(i) for w in xyz.T], axis=1)
        triangles = i.reshape(-1, 3)
        order = np.sort(triangles, axis=1)
        good = np.nonzero(np.diff(order, axis=1).all(1))[0]
        ids = good[np.unique(order[good], axis=0, return_index=True)[1]]
        a = np.zeros(len(ids), dtype=stl)
        a["v"] = coords[triangles[ids]]
        result[key] = bytes(80) + len(a).to_bytes(4, "little") + a.tobytes()
    return result


class PixelSim(Sim):
    def __init__(self, path=SCENE_PATH):
        super().__init__(render=False, light_render=True)
        old = self.model
        self.model = mujoco.MjModel.from_xml_path(str(path), assets=compact())
        for field in (
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_iquat",
            "dof_M0",
            "geom_contype",
            "geom_conaffinity",
            "cam_pos",
            "cam_quat",
        ):
            np.testing.assert_array_equal(
                getattr(old, field), getattr(self.model, field)
            )
        self.model.vis.quality.offsamples = 0
        self.model.vis.quality.shadowsize = 0
        self.data = mujoco.MjData(self.model)
        self._cubes = {name: self.data.body(name) for name in self._cubes}
        self._assembly = self.data.body("assembly_area")
        self._renderer = mujoco.Renderer(self.model, height=240, width=320)
