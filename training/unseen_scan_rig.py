"""Generate physical views for offline registration. No policy or robot state."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from scan_box import SHOTS

SIDE = 320


def rig():
    # Keep exactly the meshes, UVs and side conventions of the manipulation scene.
    original = ET.parse(Path("scene/scene.xml"))
    doc = ET.fromstring("""
    <mujoco>
      <visual>
        <global offwidth="320" offheight="320"/>
        <quality offsamples="2"/>
        <headlight ambient=".3 .3 .3" diffuse=".6 .6 .6" specular="0 0 0"/>
      </visual>
      <asset/>
      <worldbody>
        <camera name="over" pos="0 0 .24" fovy="24.8148371"/>
        <geom type="box" size=".12 .12 .005" pos="0 0 -.005" rgba=".5 .48 .46 1"/>
      </worldbody>
    </mujoco>
    """)
    asset = doc.find("asset")
    asset.append(original.find(".//mesh[@name='face_plate']"))
    rotations = []
    for i in range(4):
        body = ET.SubElement(doc.find("worldbody"), "body", name=f"sample_{i}")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size=".0199 .0199 .0199")
        for j in range(6):
            name = f"cube_{i}_face_{j}"
            geom = original.find(f".//geom[@name='{name}']")
            ET.SubElement(
                asset,
                "texture",
                name=name,
                type="2d",
                builtin="flat",
                width="128",
                height="128",
            )
            ET.SubElement(asset, "material", name=name, texture=name, specular="0")
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh="face_plate",
                material=name,
                pos=geom.get("pos"),
                xyaxes=geom.get("xyaxes"),
                mass="0",
                contype="0",
                conaffinity="0",
            )
            if i == 0:
                x, y = np.fromstring(geom.get("xyaxes"), sep=" ").reshape(2, 3)
                rotations.append(np.stack([x, y, np.cross(x, y)]))
    return mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode")), rotations


def picture(model, textures):
    for i, face in enumerate(textures.reshape(24, 128, 128, 3)):
        pos, channels = model.tex_adr[i], model.tex_nchannel[i]
        model.tex_data[pos : pos + 128 * 128 * channels].reshape(128, 128, channels)[
            :, :, :3
        ] = face


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def capture(directory, textures, seed, index):
    m, axes = rig()
    picture(m, textures)
    data = mj.MjData(m)
    rng = np.random.default_rng([seed, index, 347])
    directory.mkdir(exist_ok=True, parents=True)
    records = []
    with mj.Renderer(m, height=SIDE, width=SIDE) as renderer:
        for shot, frame in zip(SHOTS, axes, strict=True):
            for i, q in enumerate(data.qpos.reshape(4, 7)):
                xy = np.array([-0.022 + 0.044 * (i % 2), 0.022 - 0.044 * (i // 2)])
                q[:2] = xy + rng.uniform(-0.00045, 0.00045, 2)
                q[2] = 0.02
                R = yaw(np.deg2rad(rng.uniform(-2, 2))) @ frame
                mj.mju_mat2Quat(q[3:], R.ravel())
            m.cam_pos[0] = [
                *rng.uniform(-0.00045, 0.00045, 2),
                rng.uniform(0.238, 0.242),
            ]
            mj.mju_mat2Quat(
                m.cam_quat[0], yaw(np.deg2rad(rng.uniform(-1.3, 1.3))).ravel()
            )
            light = rng.uniform(0.75, 1.14) * rng.uniform(0.95, 1.05, 3)
            m.vis.headlight.ambient[:] = light * 0.33
            m.vis.headlight.diffuse[:] = light * 0.67
            mj.mj_forward(m, data)
            renderer.update_scene(data, camera="over")
            rgb = renderer.render()
            quality = int(rng.integers(82, 96))
            Image.fromarray(rgb).save(directory / (shot + ".jpg"), quality=quality)
            records.append(
                {
                    "name": shot,
                    "poses": data.qpos.tolist(),
                    "camera": m.cam_pos[0].tolist(),
                    "quaternion": m.cam_quat[0].tolist(),
                    "light": light.tolist(),
                    "quality": quality,
                }
            )
    return records
