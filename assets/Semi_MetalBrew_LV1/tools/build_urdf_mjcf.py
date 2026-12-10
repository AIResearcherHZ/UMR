import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_xml(path, root):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def element(parent: ET.Element, path: str) -> ET.Element:
    result = parent.find(path)
    if result is None:
        raise ValueError(f"参考模型缺少 {path}")
    return result


def fmt(values):
    return " ".join(f"{value:.16g}" for value in values)


def quat(rotation):
    return fmt(rotation.as_quat(scalar_first=True))


def update_pose(body, origin, position, rotation):
    xyz = fmt(position)
    body.attrib.update(pos=xyz, quat=quat(rotation))
    origin.attrib.update(xyz=xyz, rpy=fmt(rotation.as_euler("xyz")))


def build(root, payload):
    cfg = read_json(root / "tools/model_config.json")
    name = root.name
    model = ET.Element("mujoco", model=name)
    ET.SubElement(
        model, "compiler", angle="radian", meshdir="meshes", autolimits="true"
    )
    ET.SubElement(model, "option", cfg["option"])
    robot = ET.Element("robot", name=name)
    ET.SubElement(
        ET.SubElement(robot, "mujoco"),
        "compiler",
        discardvisual="false",
        strippath="false",
        fusestatic="false",
    )
    ET.SubElement(robot, "link", name="world")
    default = ET.SubElement(model, "default")
    ET.SubElement(default, "geom", density="0", condim="1", friction="1 0.005 0.0001")
    for cls, motor in cfg["joint_defaults"].items():
        ET.SubElement(
            ET.SubElement(default, "default", {"class": cls}),
            "joint",
            {k: motor[k] for k in ("armature", "damping", "frictionloss")},
        )
    assets = ET.SubElement(model, "asset")
    color = cfg["robot_color"]
    if color:
        ET.SubElement(assets, "material", name="robot", rgba=color)
    bodies = {"world": ET.SubElement(model, "worldbody")}
    frames = {"world": np.eye(3)}
    origins = {
        "world": np.zeros(3),
        **{key: np.asarray(v["origin"]) for key, v in payload["links"].items()},
    }
    for key, spec in cfg["links"].items():
        data = payload["links"][key]
        parent = spec["parent"]
        body = bodies[key] = ET.SubElement(bodies[parent], "body", name=key)
        link = ET.SubElement(robot, "link", name=key)
        frame = np.eye(3)
        if parent == "world":
            joint = ET.SubElement(robot, "joint", name="world_to_base", type="fixed")
        else:
            joint_name = key.removesuffix("_link") + "_joint"
            axis = np.asarray(payload["joint_axes_robot"][key])
            local = np.fromstring(spec["axis"], sep=" ")
            if key.endswith("_elbow_link"):
                distal = origins[key.replace("elbow", "wrist_roll")] - origins[key]
                frame = Rotation.align_vectors(
                    [axis, distal], [local, [1, 0, 0]], weights=[np.inf, 1]
                )[0].as_matrix()
            else:
                frame = Rotation.align_vectors([axis], [local])[0].as_matrix()
            joint = ET.SubElement(robot, "joint", name=joint_name, type="revolute")
            ET.SubElement(joint, "axis", xyz=spec["axis"])
            motor = cfg["joint_defaults"][spec["motor"]]
            low, high = spec["range"].split()
            ET.SubElement(
                joint,
                "limit",
                lower=low,
                upper=high,
                effort=motor["effort"],
                velocity=spec["velocity"],
            )
            if "passive" in spec:
                ET.SubElement(joint, "dynamics", spec["passive"])
            hinge = ET.SubElement(
                body,
                "joint",
                {"class": spec["motor"]},
                name=joint_name,
                type="hinge",
                range=spec["range"],
                axis=spec["axis"],
            )
            if "armature" in spec:
                hinge.set("armature", spec["armature"])
        frames[key] = frame
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=key)
        update_pose(
            body,
            ET.SubElement(joint, "origin"),
            frames[parent].T @ (origins[key] - origins[parent]),
            Rotation.from_matrix(frames[parent].T @ frame),
        )
        center = fmt(frame.T @ data["com_link"])
        tensor = frame.T @ np.asarray(data["inertia_com"]) @ frame
        moments, principal = np.linalg.eigh(tensor)
        if moments[0] <= 0 or moments[2] > moments[0] + moments[1]:
            raise ValueError(f"无效惯量 {key}: {moments}")
        principal[:, 2] = np.cross(principal[:, 0], principal[:, 1])
        mass = str(data["mass"])
        ET.SubElement(
            body,
            "inertial",
            mass=mass,
            pos=center,
            quat=quat(Rotation.from_matrix(principal)),
            diaginertia=fmt(moments),
        )
        inertia = ET.SubElement(link, "inertial")
        ET.SubElement(inertia, "origin", xyz=center, rpy="0 0 0")
        ET.SubElement(inertia, "mass", value=mass)
        indices = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
        ET.SubElement(
            inertia,
            "inertia",
            dict(
                zip(
                    ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"),
                    fmt(tensor[indices]).split(),
                    strict=True,
                )
            ),
        )
        for filename in data["mesh_files"]:
            mesh = Path(filename).stem
            ET.SubElement(assets, "mesh", name=mesh, file=filename)
            rotation = Rotation.from_matrix(frame.T)
            contact, affinity = spec["contact"]
            geom = ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=mesh,
                quat=quat(rotation),
                contype=contact,
                conaffinity=affinity,
                group="0",
            )
            if color:
                geom.set("material", "robot")
            for tag in ("visual", "collision"):
                shape = ET.SubElement(link, tag)
                ET.SubElement(
                    shape, "origin", xyz="0 0 0", rpy=fmt(rotation.as_euler("xyz"))
                )
                ET.SubElement(
                    ET.SubElement(shape, "geometry"),
                    "mesh",
                    filename=f"meshes/{filename}",
                )
                if color and tag == "visual":
                    ET.SubElement(
                        ET.SubElement(shape, "material", name="robot"),
                        "color",
                        rgba=color,
                    )
    for camera, data in payload["cameras"].items():
        parent = data["parent"]
        key = f"{camera}_link"
        head = camera == "head_camera"
        body = ET.SubElement(bodies[parent], "body", name=key)
        link = ET.SubElement(robot, "link", name=key)
        joint = ET.SubElement(
            robot, "joint", name=f"{camera}_{cfg['camera_joint_suffix']}", type="fixed"
        )
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=key)
        update_pose(
            body,
            ET.SubElement(joint, "origin"),
            frames[parent].T @ data["position_m"],
            Rotation.from_matrix(frames[parent].T @ data["basis"]),
        )
        optics = ET.SubElement(
            body, "camera", name=camera, xyaxes="0 -1 0 0 0 1", resolution="640 480"
        )
        if head:
            optics.attrib.update(
                projection="fisheye",
                sensorsize="0.0064 0.0048",
                focalpixel=fmt([640 / np.deg2rad(210)] * 2),
            )
        else:
            optics.set("fovy", "100")
            ET.SubElement(
                body,
                "geom",
                name=f"{camera}_lens",
                type="cylinder",
                fromto="0 0 0 -0.006 0 0",
                size="0.005",
                rgba="0.06 0.08 0.10 1",
                density="0",
                contype="0",
                conaffinity="0",
                group="0",
            )
            visual = ET.SubElement(link, "visual")
            ET.SubElement(
                visual, "origin", xyz="-0.003 0 0", rpy="0 1.570796326794897 0"
            )
            ET.SubElement(
                ET.SubElement(visual, "geometry"),
                "cylinder",
                radius="0.005",
                length="0.006",
            )
            ET.SubElement(
                ET.SubElement(visual, "material", name="camera_lens"),
                "color",
                rgba="0.06 0.08 0.10 1",
            )
        sensor = ET.SubElement(
            ET.SubElement(robot, "gazebo", reference=key),
            "sensor",
            name=camera,
            type="wideanglecamera" if head else "camera",
        )
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "30"
        cam = ET.SubElement(sensor, "camera")
        ET.SubElement(cam, "horizontal_fov").text = (
            str(np.deg2rad(210)) if head else "2.018186281949445"
        )
        image = ET.SubElement(cam, "image")
        for tag, value in (("width", "640"), ("height", "480"), ("format", "R8G8B8")):
            ET.SubElement(image, tag).text = value
        if head:
            lens = ET.SubElement(cam, "lens")
            ET.SubElement(lens, "type").text = "equidistant"
            ET.SubElement(lens, "cutoff_angle").text = str(np.deg2rad(105))
        else:
            clip = ET.SubElement(cam, "clip")
            ET.SubElement(clip, "near").text = "0.01"
            ET.SubElement(clip, "far").text = "100"
    custom = ET.SubElement(model, "custom")
    for side, hand in payload["hand_mounts"].items():
        ET.SubElement(
            custom,
            "numeric",
            name=f"{side}_hand_mount",
            data=fmt(frames[hand["parent"]].T @ hand["position_m"]),
        )
    actuators = ET.SubElement(model, "actuator")
    for joint_name in cfg["actuator_order"]:
        spec = cfg["links"][joint_name.removesuffix("_joint") + "_link"]
        motor = cfg["joint_defaults"][spec["motor"]]
        effort = motor["effort"]
        ET.SubElement(
            actuators,
            "position",
            name=joint_name,
            joint=joint_name,
            kp=motor["kp"],
            kv=motor["kv"],
            ctrlrange=spec["range"],
            forcerange=f"-{effort} {effort}",
        )
    write_xml(root / f"{name}.xml", model)
    write_xml(root / f"{name}.urdf", robot)
    for path in root.glob(f"scene_{name}*.xml"):
        scene = ET.parse(path).getroot()
        offset = 0.0
        if path.stem != f"scene_{name}":
            chassis = ET.parse(root / element(scene, "include").attrib["file"])
            carriage = element(chassis.getroot(), ".//body[@name='lift_carriage']")
            offset = sum(
                float(x.attrib["pos"].split()[2])
                for x in (carriage, element(carriage, "frame"))
            )
        for side, hand in payload["hand_mounts"].items():
            pos = origins[hand["parent"]] + hand["position_m"]
            pos[2] += offset
            element(scene, f"worldbody/body[@name='{side}_hand_target']").set(
                "pos", fmt(pos)
            )
        write_xml(path, scene)


if __name__ == "__main__":
    build(ROOT, read_json(ROOT / "tools/links.json"))
