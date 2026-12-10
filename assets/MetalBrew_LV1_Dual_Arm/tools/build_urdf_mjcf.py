import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SEMI = ROOT.parent / ROOT.name.replace("MetalBrew_LV1_Dual_Arm", "Semi_MetalBrew_LV1")
sys.path.insert(0, str(SEMI / "tools"))
builder = importlib.import_module(Path(__file__).stem)


def main():
    source = builder.read_json(SEMI / "tools/links.json")
    config = builder.read_json(ROOT / "tools/fixture.json")
    fixture = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path.home() / "Downloads/手臂固定底座（urdf版）.step"
    )
    from mount_geometry import read_fixture

    base, landmarks, fixture_hash = read_fixture(
        fixture,
        config,
        ROOT / "meshes",
    )
    links = {"base_link": base}
    axes, sources, mounts = {}, {}, {}
    cameras, hands = source["cameras"], source["hand_mounts"]
    cameras = {key: value for key, value in cameras.items() if "wrist" in key}
    for side in ("right", "left"):
        shoulder = f"{side}_shoulder_pitch_link"
        roll = f"{side}_shoulder_roll_link"
        yaw = f"{side}_shoulder_yaw_link"
        pivot = np.asarray(source["links"][shoulder]["origin"])
        target = np.asarray(landmarks[shoulder]["origin"])
        target_axis = landmarks[shoulder]["axis"]
        start_axis = np.asarray(source["joint_axes_robot"][shoulder])
        mount = Rotation.align_vectors(
            [target_axis, landmarks[roll]["axis"]],
            [start_axis, source["joint_axes_robot"][roll]],
            weights=[np.inf, 1],
        )[0].as_matrix()
        roll_center = np.asarray(source["links"][roll]["origin"])
        roll_axis = mount @ source["joint_axes_robot"][roll]
        reach = mount @ (np.asarray(source["links"][yaw]["origin"]) - roll_center)
        reference_reach = (
            np.asarray(landmarks[yaw]["origin"]) - landmarks[roll]["origin"]
        )
        angle = np.arctan2(
            roll_axis @ np.cross(reach, reference_reach),
            reach @ reference_reach
            - (reach @ roll_axis) * (reference_reach @ roll_axis),
        )
        clock = Rotation.from_rotvec(angle * roll_axis).as_matrix()
        arm = clock @ mount
        mounted_roll = target + mount @ (roll_center - pivot)
        mounts[side] = {
            "shoulder_origin_m": target.tolist(),
            "source_shoulder_origin_m": pivot.tolist(),
            "mount_rotation": mount.tolist(),
            "roll_flange_offset_m": (mounted_roll - landmarks[roll]["origin"]).tolist(),
            "roll_clocking_deg": float(np.rad2deg(angle)),
        }
        for key, value in source["links"].items():
            if not key.startswith(f"{side}_"):
                continue
            data = copy.deepcopy(value)
            rotation = mount if key == shoulder else arm
            origin = np.asarray(data["origin"])
            data["origin"] = (
                target
                if key == shoulder
                else mounted_roll + arm @ (origin - roll_center)
            ).tolist()
            data["com_link"] = (rotation @ data["com_link"]).tolist()
            data["inertia_com"] = (
                rotation @ np.asarray(data["inertia_com"]) @ rotation.T
            ).tolist()
            data["source_origin_cad_mm"] = data.pop("origin_cad_mm")
            axis = rotation @ source["joint_axes_robot"][key]
            if np.dot(axis, config["axis_sign_reference"][key]) < 0:
                axis = -axis
            axes[key] = axis.tolist()
            sources[key] = source["joint_sources"][key]
            for filename in data["mesh_files"]:
                mesh = trimesh.load_mesh(SEMI / "meshes" / filename, process=False)
                mesh.vertices = np.asarray(mesh.vertices) @ rotation.T
                (ROOT / "meshes" / filename).write_bytes(mesh.export(file_type="stl"))
                data["bbox_mesh_local_m"] = mesh.bounds.tolist()
                bounds = np.asarray(data.pop("bbox_step_local_m"))
                corners = np.array(np.meshgrid(*bounds.T)).reshape(3, -1).T @ rotation.T
                data["bbox_source_envelope_local_m"] = [
                    corners.min(axis=0).tolist(),
                    corners.max(axis=0).tolist(),
                ]
                data["source_bbox_max_error_m"] = data.pop("bbox_max_error_m")
            if not data["mesh_files"]:
                (ROOT / "meshes" / f"{key}.STL").unlink(missing_ok=True)
            links[key] = data
        hand = hands[side]
        hand["position_m"] = (arm @ hand["position_m"]).tolist()
        camera = cameras[f"{side}_wrist_camera"]
        camera["position_m"] = (arm @ camera["position_m"]).tolist()
        camera["basis"] = (arm @ camera["basis"]).tolist()
    payload = {
        "metadata": {
            "visual_mesh": source["metadata"]["visual_mesh"],
            "arm_source": f"../../{SEMI.name}/tools/links.json",
            "base_source": fixture.name,
            "fixture_sha256": fixture_hash,
            "fixture_landmarks": landmarks,
            "step": source["metadata"]["step"],
            "step_sha256": source["metadata"]["step_sha256"],
            "material_sha256": source["metadata"]["materials_sha256"],
            "generated_mass_kg": sum(link["mass"] for link in links.values()),
            "arm_mount_transforms": mounts,
        },
        "cameras": cameras,
        "hand_mounts": hands,
        "joint_axes_robot": axes,
        "joint_sources": sources,
        "links": links,
    }
    builder.write_json(ROOT / "tools/links.json", payload)
    builder.build(ROOT, payload)


if __name__ == "__main__":
    main()
