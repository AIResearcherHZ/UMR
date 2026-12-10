"""UMR adapter for OakInk2's two free-root XHands, not a G1 skeleton.

The provided robot.npz animates the release's collision palm meshes. MetalBrew
has no articulated fingers: match the observable rigid palms to the wrist end
meshes, not individual finger joints. Each palm/end pair gets a fixed-template
UMR correspondence AE; the sequence optimizer tracks its moving exterior slots
and transports the target's canonical normals in the source surface frame.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from mujoco_geom_surface import geom_local_mesh
from surface_sampling import _farthest_point_indices

_SCRIPTS = Path(__file__).resolve().parent
_TRAINER = _SCRIPTS / "train_correspondence_template_residual_ae.py"
_SIDES = ("right", "left")  # free-root-qpos-wxyz-v1 release order
_TRAIN_SLOTS = 192
_SOLVE_SLOTS = 15  # UMR hand segment default


def _visible_surface(model, data, geom):
    """First-hit ray samples + face normals, expressed in the owning body."""
    vertices, _ = geom_local_mesh(model, geom)
    vertices = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    lo, hi = vertices.min(0), vertices.max(0)
    center = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo) / 2
    grid = np.linspace(-radius, radius, 31)
    u, v = np.meshgrid(grid, grid)
    body = model.geom_bodyid[geom]
    normals, points = [], []
    n = np.empty(3)
    directions = np.concatenate((np.eye(3), -np.eye(3),
                                 np.array(np.meshgrid(*[[-1., 1.]] * 3)).reshape(3, -1).T))
    for direction in directions:
        direction = direction / np.linalg.norm(direction)
        tangent = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
        tangent /= np.linalg.norm(tangent)
        origins = (center - 1.1 * radius * direction + u.ravel()[:, None] * tangent
                   + v.ravel()[:, None] * np.cross(direction, tangent))
        for origin in origins:
            distance = mj.mj_rayMesh(model, data, geom, origin, direction, n)
            if distance >= 0:
                points.append(origin + distance * direction)
                normals.append(n.copy())
    if len(points) < _TRAIN_SLOTS:
        raise ValueError(f"Not enough exterior samples for geom {geom}: {len(points)}")
    axes = data.xmat[body].reshape(3, 3)
    return (np.asarray(points) - data.xpos[body]) @ axes, np.asarray(normals) @ axes


def _train_pair(directory, source, target):
    """Fit ordered source-template slots to an unordered canonical end surface."""
    directory.mkdir()
    dataset = directory / "clouds.npz"
    np.savez(dataset, names=["palm", "end"], custom_robot_name="end",
             points=np.stack((source, target)).astype(np.float32))
    subprocess.run([
        sys.executable, str(_TRAINER), "--data", str(dataset), "--out-dir", str(directory),
        "--template-name", "palm", "--template-sort", "none", "--batch-size", "1",
        "--fixed-template", "--normalize", "none", "--num-points", str(len(source)),
        "--latent-dim", "64", "--hidden-dim", "96", "--epochs", "240", "--device", "cpu",
        "--save-every", "0", "--log-every", "240",
    ], check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1"})
    with np.load(directory / "correspondence_slots_final.npz") as archive:
        return archive["reconstructed_slots"][1]


class OakSolver:
    def __init__(self, robot: str, cache: Path):
        self.robot = robot
        self.xml = _SCRIPTS.parent / "assets" / robot / f"{robot}.xml"
        self.model = mj.MjModel.from_xml_path(str(self.xml))
        self.cache = Path(cache) / "oakink2" / robot
        self.data = mj.MjData(self.model)
        mj.mj_kinematics(self.model, self.data)
        self.bodies = [self.model.body(f"{side}_wrist_pitch_link").id for side in _SIDES]
        self.workspace = self.data.xpos[self.bodies].mean(0)
        # Derive the bimanual registration from the named wrists in rest FK.
        handed_up = np.sign(self.data.xpos[self.bodies[1], 1] - self.data.xpos[self.bodies[0], 1])
        self.world = np.array([[0., -1., 0.], [handed_up, 0., 0.], [0., 0., handed_up]])
        self._root = None
        self._solver = None

    def _fit(self, tmp, palm_assets):
        fields = {k: [] for k in ("source_local", "goal_normal_local", "target_local",
                                  "target_normal_local", "training_source", "training_target",
                                  "reconstructed_target")}
        for h, side in enumerate(_SIDES):
            # The simplified palm vertices are in the release's {side}_hand_link
            # (free root) frame, where -Z is distal and +X is the thumb side.
            palm = mj.MjModel.from_xml_string(
                '<mujoco><asset><mesh name="p" file="p.obj"/></asset><worldbody>'
                '<geom type="mesh" mesh="p"/></worldbody></mujoco>', {"p.obj": palm_assets[h]})
            pd = mj.MjData(palm)
            mj.mj_kinematics(palm, pd)
            source, _ = _visible_surface(palm, pd, 0)
            body = self.bodies[h]
            target, target_normals = _visible_surface(self.model, self.data,
                                                      int(self.model.body_geomadr[body]))
            radial = self.world[1, 0] * (1 if h == 0 else -1)
            # Align distal to world +X and thumb towards midline, then bind
            # in the actual wrist body frame (Dual wrists have a rest tilt).
            canonical = self.data.xmat[body].reshape(3, 3).T @ np.array(
                [[0., 0., -1.], [radial, 0., 0.], [0., -radial, 0.]])
            source = source[_farthest_point_indices(source, _TRAIN_SLOTS, 0)] @ canonical.T
            train_target = target[_farthest_point_indices(target, _TRAIN_SLOTS, 1)]
            # Isotropic shape normalization preserves normals and aspect ratios.
            src_size = np.ptp(source, axis=0).max()
            dst_size = np.ptp(train_target, axis=0).max()
            center = (train_target.max(0) + train_target.min(0)) / 2
            train_src = (source - (source.max(0) + source.min(0)) / 2) / src_size
            train_dst = (train_target - center) / dst_size
            learned = _train_pair(tmp / side, train_src, train_dst)
            keep = _farthest_point_indices(train_src, _SOLVE_SLOTS, 0)
            # Bind learned robot slots back to measured exterior surface points,
            # never to a joint center or a guessed fingertip.
            _, idx = cKDTree(target).query(learned[keep] * dst_size + center)
            fields["target_local"].append(target[idx])
            fields["target_normal_local"].append(target_normals[idx])
            fields["source_local"].append((train_src[keep] * dst_size + center) @ canonical)
            fields["goal_normal_local"].append(target_normals[idx] @ canonical)
            fields["training_source"].append(train_src)
            fields["training_target"].append(train_dst)
            fields["reconstructed_target"].append(learned)
        return {k: np.stack(v) for k, v in fields.items()}

    def prepare(self, folder: Path):
        """Train once per dataset geometry / target, safe across batch workers."""
        root = Path(folder).resolve().parent.parent
        if root == self._root:
            return
        geo = root / "collision_simplified"
        hand_map = json.loads((geo / "explicit-mesh-map.json").read_text())["hands"]
        palms = [(geo / hand_map[f"{s}_hand_link"]).read_bytes() for s in _SIDES]
        digest = hashlib.sha256()
        for item in [*palms, self.xml.read_bytes(), _TRAINER.read_bytes(), Path(__file__).read_bytes()]:
            digest.update(item)
        for body in self.bodies:
            for arr in geom_local_mesh(self.model, int(self.model.body_geomadr[body])):
                digest.update(np.ascontiguousarray(arr))
        self.cache.mkdir(parents=True, exist_ok=True)
        path = self.cache / f"{digest.hexdigest()[:20]}.npz"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                with tempfile.TemporaryDirectory(dir=self.cache) as work:
                    tmp = Path(work)
                    fields = self._fit(tmp, palms)
                    np.savez(tmp / "slots.npz", **fields)
                    os.replace(tmp / "slots.npz", path)
        with np.load(path) as slots:
            self._source = slots["source_local"]
            self._normal = slots["goal_normal_local"]
            self._target = slots["target_local"].reshape(-1, 3)
            self._target_normal = slots["target_normal_local"].reshape(-1, 3)
        self._solver = None
        self._root = root

    def _goals(self, qpos):
        hands = qpos.reshape(-1, 2, 19)
        roots = hands[..., :3]
        # There is no observed torso. A single rigid translation registers the
        # bimanual workspace per sequence; never center the two hands separately.
        center = np.median(roots.mean(axis=1), axis=0)
        positions = (roots - center) @ self.world.T + self.workspace
        rotations = Rotation.from_quat(hands[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix()
        axes = self.world @ rotations.reshape(-1, 2, 3, 3)
        points = positions[:, :, None, :] + self._source @ axes.swapaxes(-2, -1)
        normals = self._normal @ axes.swapaxes(-2, -1)
        return points.reshape(len(qpos), -1, 3), normals.reshape(len(qpos), -1, 3)

    def solve(self, folder: Path) -> np.ndarray:
        """Return native-rate target MJCF qpos, one row per source frame."""
        self.prepare(folder)
        if self._solver is None:
            from any4hdmi_solver import SlotSolver
            ids = np.repeat(self.bodies, _SOLVE_SLOTS)
            self._solver = SlotSolver(self.model, ids, self._target, self._target_normal,
                                      np.full(len(ids), 10.), np.ones(len(ids)))
        with np.load(Path(folder) / "robot.npz") as data:
            qpos = data["qpos"]
        if qpos.ndim != 2 or qpos.shape[1] != 38 or not len(qpos):
            raise ValueError(f"{folder}: expected [T,38] free-root XHand qpos, got {qpos.shape}")
        return self._solver.solve(*self._goals(qpos))
