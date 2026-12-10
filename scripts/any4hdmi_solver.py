"""UMR surface-point/transported-normal optimization for fixed-base MetalBrew.

This is the fixed-base, box-constrained form of ``solve_frame_body_segment_qp``
(retarget_smpl_to_humanoid_surface_vector.py). The rows are the same surface,
velocity and acceleration residuals. No end-effector or body-frame tasks are
used. Summing rigid-body slot moments before forming J.T @ J and J.T @ r
makes it practical to process millions of frames without subsampling them.
"""
from __future__ import annotations

import ctypes as ct
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import mujoco
from xml.etree import ElementTree
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DUAL = "MetalBrew_LV1_Dual_Arm"
SEMI = "Semi_MetalBrew_LV1"
CHUNK = 1024


@lru_cache(maxsize=None)
def _model(robot):
    if robot not in (DUAL, SEMI, "g1"):
        raise ValueError(f"Unknown robot: {robot}")
    xml = "g1_29dof" if robot == "g1" else robot
    return mujoco.MjModel.from_xml_path(str(ROOT / "assets" / robot / (xml + ".xml")))


@lru_cache(maxsize=1)
def _native():
    """Link the small C99 kernel to the *running* MuJoCo wheel, once per ABI."""
    pkg = Path(mujoco.__file__).resolve().parent
    source = Path(__file__).with_name("any4hdmi_surface.c")
    darwin = sys.platform == "darwin"
    lib, = pkg.glob("libmujoco.*.dylib" if darwin else "libmujoco.so.*")
    key = hashlib.sha256(source.read_bytes() + str(lib).encode() + platform.machine().encode()).hexdigest()[:24]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "umr" / "native"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / (key + (".dylib" if darwin else ".so"))
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                dest = Path(tmp) / binary.name
                subprocess.run([os.environ.get("CC", "cc"), "-O3", "-std=c99", "-fPIC",
                                "-dynamiclib" if darwin else "-shared", "-I", str(pkg / "include"),
                                str(source), str(lib), f"-Wl,-rpath,{pkg}", "-o", str(dest)], check=True)
                os.replace(dest, binary)
    dll = ct.CDLL(str(binary))
    ptr, integer = ct.c_void_p, ct.c_int
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dll.surface_solve.argtypes = [ptr, ptr, integer, ids, arr, arr, integer, integer, arr, arr, arr, integer]
    dll.compose_yaw.argtypes = [integer, arr, integer, integer, arr, ct.c_double, ct.c_double, ct.c_double]
    dll.compose_yaw.restype = None
    dll.surface_solve.restype = integer
    dll.g1_goals.argtypes = [ptr, ptr, integer, arr, integer, arr, ct.c_double, integer, integer,
                             ids, arr, arr, arr]
    dll.g1_goals.restype = None
    return dll


def _matrix(a, shape, name):
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite, shape {shape}, got {a.shape}")
    return a


def _ids(a, model):
    ids = np.asarray(a)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or
            ids.min() < 0 or ids.max() >= model.nbody):
        raise ValueError(f"Invalid surface body IDs for model with {model.nbody} bodies")
    return np.ascontiguousarray(ids, dtype=np.int32)


def _rowvec(rot, vec):
    return np.einsum("nij,nj->ni", rot, vec)


class SlotSolver:
    """Solve observations of corresponding surface points/normals in target world space."""

    def __init__(self, robot, target_body_id, target_local, target_normal_local,
                 point_cost, normal_cost, qpos0=None):
        self.model = _model(robot) if isinstance(robot, str) else robot
        m = self.model
        if not (m.nv == m.nq == m.njnt and np.all(m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
                and np.all(m.body_jntnum <= 1)):
            raise ValueError("SlotSolver requires a fixed-base model with one scalar hinge per moving body")
        self.data = mujoco.MjData(m)
        self.qpos0 = _matrix(m.qpos0 if qpos0 is None else qpos0, (m.nq,), "qpos0").copy()
        limited = m.jnt_limited.astype(bool)
        self.qpos0[limited] = np.clip(self.qpos0[limited], *m.jnt_range[limited].T)
        # Fit all remaining hinges in the neutral waist frame. With hand-only
        # observations this is also the final frame: there is no waist signal.
        self._yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")
        if self._yaw >= 0:
            self.qpos0[self._yaw] = 0.
        ids = _ids(target_body_id, m)
        S = len(ids)
        local = _matrix(target_local, (S, 3), "target_local")
        normals = _matrix(target_normal_local, (S, 3), "target_normal_local")
        w = self._w = _matrix(point_cost, (S,), "point_cost")
        v = _matrix(normal_cost, (S,), "normal_cost")
        if np.any(w < 0) or np.any(v < 0) or not (np.any(w) or np.any(v)):
            raise ValueError("Surface costs must be nonnegative with at least one active observation")
        self._body_id, self._b = np.unique(ids, return_inverse=True)
        self._sets = [np.flatnonzero(self._b == b) for b in range(len(self._body_id))]
        self._body = np.empty((len(self._sets), 13))
        self._wu = np.empty_like(local)
        self._vn = v[:, None] * normals
        for b, idx in enumerate(self._sets):
            weight = w[idx].sum()
            center = (w[idx] @ local[idx]) / weight if weight else np.zeros(3)
            u = local[idx] - center
            self._wu[idx] = w[idx, None] * u
            second = self._wu[idx].T @ u + self._vn[idx].T @ normals[idx]
            self._body[b, 0] = weight
            self._body[b, 1:4] = center
            self._body[b, 4:] = (np.trace(second) * np.eye(3) - second).ravel()
        # UMR velocity / acceleration penalties, damping and per-iteration box.
        # First pose is solved to convergence within a larger iteration budget;
        # subsequent frames use the batch default of one warm-started SQP step.
        self._settings = np.array([1.0, 0.5, 1e-4, 0.15, 32, 1])
        self._lib = _native()

    def _solve_chunk(self, goals, first, output):
        failed = self._lib.surface_solve(self.model._address, self.data._address, len(self._sets),
                                         self._body_id, self._body, goals, len(goals), first,
                                         self.qpos0, output, self._settings, self._yaw)
        if failed >= 0:
            raise ArithmeticError(f"Surface QP failed at frame {failed}")

    def solve(self, points, normals):
        """Solve one clip, beginning from qpos0 each time. Shapes [T,S,3]."""
        points, normals = np.asarray(points), np.asarray(normals)
        if points.ndim != 3 or points.shape[1:] != (len(self._w), 3) or normals.shape != points.shape:
            raise ValueError("Expected matching points and normals of shape [T,S,3]")
        output = np.empty((len(points), self.model.nq))
        for i in range(0, len(points), CHUNK):
            p = points[i:i+CHUNK]
            n = normals[i:i+CHUNK]
            if not np.isfinite(p).all() or not np.isfinite(n).all():
                raise ValueError("Non-finite surface observation")
            goals = np.empty((len(p), len(self._sets), 12))
            for b, idx in enumerate(self._sets):
                pt = p[:, idx, :].transpose(0, 2, 1)
                nt = n[:, idx, :].transpose(0, 2, 1)
                goals[:, b, :3] = pt @ self._w[idx]
                goals[:, b, 3:] = (pt @ self._wu[idx] + nt @ self._vn[idx]).reshape(-1, 9)
            self._solve_chunk(goals, i, output)
        return output


def _part(name):
    for side in ("right_", "left_"):
        if name.startswith(side):
            if "shoulder" in name:
                return side + "upper_arm"
            if "elbow" in name or "wrist_roll" in name:
                return side + "lower_arm"
            return side + "hand"
    return "head" if "head" in name else "torso"


def _costs(model, ids):
    # Keep the reference segment sampling/cost budget while using *all* learned
    # correspondences: denser coverage of one link must not increase its weight.
    config = json.loads((ROOT / "humanoid_retarget_defaults_humanoid_character.json").read_text())
    costs = config["solver"]["character_body_segment"]["cost_config"]
    parts = np.array([_part(model.body(int(b)).name) for b in ids])
    w, v = np.empty(len(ids)), np.empty(len(ids))
    for p in np.unique(parts):
        mask = parts == p
        config = costs[p]
        factor = config["sample_slots"] / mask.sum()
        w[mask] = factor * config["point_cost"]
        v[mask] = factor * config["normal_cost"]
    return w, v


class Solver:
    """G1 MJCF qpos [T,36] to fixed-base MetalBrew MJCF qpos [T,nq]."""

    def __init__(self, robot: str, correspondence: Path):
        target = _model(robot)
        src = self.source = _model("g1")
        sdata = self._sdata = mujoco.MjData(src)
        self._ref = src.body("torso_link" if robot == DUAL else "pelvis").id
        waist = ("yaw", "roll", "pitch") if robot == DUAL else ("yaw",)
        self._waist = [int(src.joint(f"waist_{axis}_joint").qposadr[0]) for axis in waist]
        if robot == SEMI:
            urdf = ElementTree.parse(ROOT / "assets" / robot / (robot + ".urdf"))
            self._yaw_speed = float(urdf.find("joint[@name='waist_yaw_joint']/limit").attrib["velocity"])
        with np.load(correspondence, allow_pickle=False) as z:
            sid, tid = _ids(z["source_body_id"], src), _ids(z["target_body_id"], target)
            if len(sid) != len(tid):
                raise ValueError("Source and target slot counts differ")
            shape = (len(sid), 3)
            slocal = _matrix(z["source_local"], shape, "source_local")
            tlocal = _matrix(z["target_local"], shape, "target_local")
            tnormal = _matrix(z["target_normal_local"], shape, "target_normal_local")
            axes = _matrix(z["source_to_target"], (3, 3), "source_to_target")
            self._scale = float(z["scale"].item())
            if not np.isfinite(self._scale) or self._scale <= 0:
                raise ValueError("Correspondence scale must be finite and positive")
            sdata.qpos[:] = _matrix(z["source_qpos0"], (src.nq,), "source_qpos0")
            self._root0 = sdata.qpos[:7].copy()
            self._waist0 = sdata.qpos[self._waist]
            self.slots = slot = SlotSolver(target, tid, tlocal, tnormal, *_costs(target, tid), z["target_qpos0"])
        # Anchor each rest-pose point exactly. At runtime it follows the scaled
        # displacement of its corresponding source surface point, expressed in
        # the source reference body. The bind-pose normal uses the rigid-body
        # version of UMR's triangle-frame transport, not a frame orientation task.
        tdata = slot.data
        tdata.qpos[:] = slot.qpos0
        mujoco.mj_kinematics(target, tdata)
        mujoco.mj_kinematics(src, sdata)
        sr = sdata.xmat[sid].reshape(-1, 3, 3)
        tr = tdata.xmat[tid].reshape(-1, 3, 3)
        self._axes = np.ascontiguousarray(axes @ sdata.xmat[self._ref].reshape(3, 3))
        scale = self._scale
        p0s = sdata.xpos[sid] + _rowvec(sr, slocal) - sdata.xpos[self._ref]
        p0t = tdata.xpos[tid] + _rowvec(tr, tlocal)
        offset = p0t - scale * (p0s @ axes.T)
        normal_src = _rowvec(sr.transpose(0, 2, 1), _rowvec(tr, tnormal) @ axes)
        self._constant = np.empty((len(slot._sets), 12))
        for b, idx in enumerate(slot._sets):
            self._constant[b, :3] = slot._w[idx] @ offset[idx]
            self._constant[b, 3:] = (offset[idx].T @ slot._wu[idx]).ravel()
        self._ids, group = np.unique(np.column_stack((sid, slot._b)).astype(np.int32),
                                     axis=0, return_inverse=True)
        self._ids = np.ascontiguousarray(self._ids)
        group = group.reshape(-1)
        self._stats = np.empty((len(self._ids), 16))
        for k, a in enumerate(self._stats):
            idx = np.flatnonzero(group == k)
            w, wu = slot._w[idx], slot._wu[idx]
            a[0] = w.sum()
            a[1:4] = scale * (w @ slocal[idx])
            a[4:7] = wu.sum(axis=0)
            a[7:] = (scale * slocal[idx].T @ wu + normal_src[idx].T @ slot._vn[idx]).ravel()

    def solve(self, qpos: np.ndarray, fps: float) -> np.ndarray:
        qpos = np.asarray(qpos)
        if qpos.ndim != 2 or qpos.shape[1] != self.source.nq:
            raise ValueError(f"Expected G1 qpos of shape [T,{self.source.nq}], got {qpos.shape}")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive finite source fps")
        slot = self.slots
        output = np.empty((len(qpos), slot.model.nq))
        for i in range(0, len(qpos), CHUNK):
            q = np.array(qpos[i:i+CHUNK], dtype=np.float64, order="C", copy=True)
            if not np.isfinite(q).all():
                raise ValueError("Non-finite G1 qpos")
            q[:, :7] = self._root0
            q[:, self._waist] = self._waist0
            B = len(slot._sets)
            goals = np.empty((len(q), B, 12))
            slot._lib.g1_goals(self.source._address, self._sdata._address, len(q), q, self._ref,
                               self._axes, self._scale, B, len(self._ids), self._ids,
                               self._stats, self._constant, goals)
            slot._solve_chunk(goals, i, output)
        if slot._yaw >= 0 and len(output):
            # Compose only after all neutral-frame QPs, including temporal
            # warm starts. Saturating yaw moves the whole upper body together.
            yaw = np.ascontiguousarray(qpos[:, self._waist[0]], dtype=np.float64)
            slot._lib.compose_yaw(len(output), output, slot.model.nq, slot._yaw, yaw,
                                  *slot.model.jnt_range[slot._yaw], self._yaw_speed / fps)
        return output
