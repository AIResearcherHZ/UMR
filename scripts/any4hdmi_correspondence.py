"""Learn G1 → MetalBrew exterior-surface slots with UMR's fixed-template AE.

The two partial robots do not have leg surfaces. Crop the G1 *template* to the
supported kinematic subtrees before training, rather than asking the network
where a foot goes on a dual arm. Body names select the represented exterior,
not matches: all target anchors come from the learned, ordered reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from mujoco_geom_surface import geom_local_mesh, mesh_geom_ids
from surface_sampling import _farthest_point_indices, _first_hit_directions, _sample_points_on_triangles

SCRIPTS = Path(__file__).resolve().parent
ASSETS = SCRIPTS.parent / "assets"
TRAINER = SCRIPTS / "train_correspondence_template_residual_ae.py"
ROBOTS = ("MetalBrew_LV1_Dual_Arm", "Semi_MetalBrew_LV1")
SLOTS = 512
SEED = 2718


@dataclass
class Surface:
    xyz: np.ndarray           # dense, visible candidates in the MJCF world frame
    normal: np.ndarray
    body: np.ndarray
    samples: np.ndarray      # FPS indices into the candidates
    data: mujoco.MjData      # canonical pose FK (used to bind local anchors)
    center: np.ndarray       # canonical shoulder midpoint
    width: float             # canonical surface wingspan


def _model_files(xml: Path):
    tree = ElementTree.parse(xml)
    meshdir = xml.parent / tree.find("compiler").get("meshdir", "")
    yield xml
    yield from (meshdir / m.attrib["file"] for m in tree.findall("asset/mesh"))


def _fingerprint(source: Path, target: Path) -> str:
    key = hashlib.sha256()
    for path in (Path(__file__), TRAINER, SCRIPTS / "mujoco_geom_surface.py",
                 SCRIPTS / "surface_sampling.py", *_model_files(source), *_model_files(target)):
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                key.update(chunk)
    return key.hexdigest()


def _surface(xml: Path, *, source: bool, dual: bool, seed: int) -> Surface:
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    for side, sign in (("left", 1), ("right", -1)):
        # Dual's upper arms point up at rest; roll and elbow signs reverse
        # when extending the arms laterally into the shared canonical pose.
        extension = -np.pi / 2 if dual and not source else np.pi / 2
        data.qpos[model.joint(f"{side}_shoulder_roll_joint").qposadr] = sign * extension
        data.qpos[model.joint(f"{side}_elbow_joint").qposadr] = extension
    mujoco.mj_forward(model, data)
    shoulders = [model.body(f"{side}_shoulder_pitch_link").id for side in ("left", "right")]
    # A fixed target base has no surface motion. On Semi, include the waist,
    # torso, and head; the G1 head is a separate mesh rigidly fixed to the torso.
    roots = shoulders if dual else [model.body("waist_yaw_link").id]
    active = np.zeros(model.nbody, dtype=bool)
    active[roots] = True
    for body in range(1, model.nbody):
        active[body] |= active[model.body_parentid[body]]
    geoms = mesh_geom_ids(model)
    geoms = geoms[active[model.geom_bodyid[geoms]]]

    # First-hit visibility should see the non-moving housing too, not invisible
    # collision duplicates. Use MuJoCo's mesh BVH instead of requiring Embree.
    visual = mesh_geom_ids(model)
    model.geom_group[:] = 1
    model.geom_group[visual] = 0
    triangles, owners = [], []
    for geom in geoms:
        vertices, faces = geom_local_mesh(model, geom)
        world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        triangles.append(world[faces])
        owners.append(np.full(len(faces), geom, dtype=np.int32))
    tri = np.concatenate(triangles)
    owners = np.concatenate(owners)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), size=32 * SLOTS, p=area2 / area2.sum())
    xyz = _sample_points_on_triangles(tri[pick], rng)
    geom = owners[pick]
    normals = cross[pick] / area2[pick, None]
    center = data.xpos[shoulders].mean(axis=0)
    radius = max(1., 2 * np.linalg.norm(np.ptp(xyz, axis=0)))
    views = np.zeros(len(xyz), dtype=np.int32)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    normal_arg = {"normal": None} if "normal:" in mujoco.mj_multiRay.__doc__ else {}
    for direction in _first_hit_directions():
        # Two independent first hits rule out most holes in the outer shell.
        ids = np.flatnonzero(views < 2)
        eye = center + direction * radius
        vectors = xyz[ids] - eye
        lengths = np.linalg.norm(vectors, axis=1)
        hit = np.empty(len(ids), dtype=np.int32)
        distance = np.empty(len(ids))
        mujoco.mj_multiRay(model, data, eye, (vectors / lengths[:, None]).ravel(),
                           group, True, -1, hit, distance, nray=len(ids),
                           cutoff=2 * radius, **normal_arg)
        views[ids] += (hit == geom[ids]) & (np.abs(distance - lengths) < 5e-5)
    visible = views >= 2
    if np.count_nonzero(visible) < SLOTS:
        raise ValueError(f"Too few first-hit exterior points on {xml}: {visible.sum()}")
    xyz = xyz[visible]
    return Surface(xyz, normals[visible], model.geom_bodyid[geom[visible]],
                   _farthest_point_indices(xyz, SLOTS, seed), data, center,
                   float(np.ptp(xyz[:, 1])))


def _anchors(surface: Surface, ids: np.ndarray, prefix: str) -> dict:
    body = surface.body[ids]
    rotations = surface.data.xmat[body].reshape(-1, 3, 3)
    def local(v):
        return np.einsum("ni,nij->nj", v, rotations)
    return {f"{prefix}_body_id": body, f"{prefix}_qpos0": surface.data.qpos.copy(),
            f"{prefix}_local": local(surface.xyz[ids] - surface.data.xpos[body]),
            f"{prefix}_normal_local": local(surface.normal[ids])}


def prepare(robot: str, cache: Path) -> Path:
    """Return a pickle-free NPZ of paired body-local anchors, training on a miss."""
    if robot not in ROBOTS:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {ROBOTS}")
    source_xml = ASSETS / "g1/g1_29dof.xml"
    target_xml = ASSETS / robot / f"{robot}.xml"
    dest = Path(cache).resolve() / robot
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "anchors.npz"
    signature = _fingerprint(source_xml, target_xml)
    if out.exists():
        with np.load(out, allow_pickle=False) as saved:
            if str(saved["fingerprint"]) == signature:
                return out

    dual = robot == ROBOTS[0]
    src = _surface(source_xml, source=True, dual=dual, seed=SEED)
    tgt = _surface(target_xml, source=False, dual=dual, seed=SEED + 1)
    # Both new fixed bases face +X, with left at +Y and world up at +Z.
    rotation = np.eye(3)
    source_cloud = (src.xyz[src.samples] - src.center) / src.width
    target_dense = (tgt.xyz - tgt.center) @ rotation / tgt.width
    target_cloud = target_dense[tgt.samples]
    dataset = dest / "canonical_clouds.npz"
    np.savez_compressed(dataset, names=["g1", robot], custom_robot_name=robot,
                        points=np.stack([source_cloud, target_cloud]).astype(np.float32))
    # Use the repository trainer unchanged. custom_robot_name keeps the G1
    # template fixed even though both samples are robots. Wingspan, rather
    # than height, is defined equivalently for all upper-body crops.
    subprocess.run([sys.executable, str(TRAINER), "--data", str(dataset), "--out-dir", str(dest),
                    "--device", "cpu", "--template-name", "g1", "--fixed-template",
                    "--normalize", "none", "--num-points", str(SLOTS), "--batch-size", "1",
                    "--latent-dim", "128", "--hidden-dim", "128", "--epochs", "500",
                    "--repulsion-weight", "0.002", "--repulsion-radius", "0.035",
                    "--edge-weight", "0.4", "--residual-weight", "0",
                    "--log-every", "100", "--save-every", "0", "--seed", str(SEED)],
                   check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    with np.load(dest / "correspondence_slots_final.npz", allow_pickle=False) as trained:
        source_ids = src.samples[trained["template_sort_index"]]
        learned = trained["reconstructed_slots"][1]
    # Bind learned target slots to an actual visible triangle sample (and
    # hence a rigid body and unit normal), not to a noisy free-space prediction.
    distances, target_ids = cKDTree(target_dense).query(learned)
    with NamedTemporaryFile(dir=dest, suffix=".npz", delete=False) as temp:
        np.savez_compressed(temp, **_anchors(src, source_ids, "source"),
                            **_anchors(tgt, target_ids, "target"),
                            robot=robot, source_to_target=rotation, scale=tgt.width / src.width,
                            projection_distance_m=distances * tgt.width, fingerprint=signature)
    Path(temp.name).replace(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=ROBOTS)
    parser.add_argument("--cache", type=Path, default=Path("output/any4hdmi/correspondence"))
    args = parser.parse_args()
    print(prepare(args.robot, args.cache))
