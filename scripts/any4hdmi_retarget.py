import argparse
import fnmatch
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ('MetalBrew_LV1_Dual_Arm', 'Semi_MetalBrew_LV1')


def discover(root):
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/g1/g1_29dof.xml'))
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    for dataset in sorted(root.iterdir()):
        if not dataset.is_dir():
            continue
        if dataset.name == 'oakink2':
            fps = json.loads((dataset / 'dataset.json').read_text())['fps']
            for item in json.loads((dataset / 'index.json').read_text())['motions']:
                folder = (dataset / item['path']).parent
                yield folder, Path(dataset.name, folder.name + '.npz'), fps, (), (), item['frames']
            continue
        manifests = sorted(dataset.rglob('manifest.json'))
        if not manifests:
            raise ValueError(f'没有动作清单：{dataset}')
        for manifest in manifests:
            meta = json.loads(manifest.read_text())
            names = meta['qpos_names']
            prefix = 'pelvis' if 'pelvis_qw' in names else 'root'
            columns = tuple(names.index(n) for n in [*(f'{prefix}_{s}' for s in ('tx','ty','tz','qw','qx','qy','qz')), *joints])
            if len(names) != meta['qpos_dim'] or len(set(names)) != len(names):
                raise ValueError(f'qpos 名称与维度不符：{manifest}')
            folder = manifest.parent / meta['motions_subdir']
            motions = sorted(folder.rglob('*.npz'))
            if len(motions) != meta['num_motions']:
                raise ValueError(f'动作数与清单不符：{manifest}')
            for motion in motions:
                key = Path(dataset.name) / manifest.parent.relative_to(dataset) / motion.relative_to(folder)
                yield motion, key, 1 / meta['timestep'], columns, tuple(names), None


@lru_cache(maxsize=None)
def model_sha256(robot):
    return hashlib.sha256((ROOT / 'assets' / robot / f'{robot}.xml').read_bytes()).hexdigest()


def matches_model(path, robot):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as motion:
        return 'model_sha256' in motion and motion['model_sha256'].item() == model_sha256(robot)


@lru_cache(maxsize=None)
def runtime(robot, correspondence, oak):
    if oak:
        from any4hdmi_oakink import OakSolver
        solver = OakSolver(robot, correspondence.parent.parent)
    else:
        from any4hdmi_solver import Solver
        solver = Solver(robot, correspondence)
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets' / robot / f'{robot}.xml'))
    return solver, [model.joint(i).name for i in range(model.njnt)], model.jnt_range.copy()


def convert(job):
    robot, correspondence, output, motion = job
    path, key, fps, columns, names, frames = motion
    solver, target_names, limits = runtime(robot, correspondence, not columns)
    extra = {}
    if columns:
        with np.load(path, allow_pickle=False) as data:
            q = data['qpos']
            if q.ndim != 2 or q.shape[1] != len(names) or not np.isfinite(q).all():
                raise ValueError(f'无效的 qpos：{path}')
            if 'fps' in data and not np.isclose(float(data['fps']), fps):
                raise ValueError(f'帧率与清单不符：{path}')
        frames = len(q)
        other = [i for i in range(len(names)) if i not in columns]
        if other:
            extra = dict(source_extra_qpos=q[:, other], source_extra_names=[names[i] for i in other])
        q = solver.solve(q if columns == tuple(range(len(names))) else q[:, columns], fps)
    else:
        q = solver.solve(path)
    if frames < 1 or q.shape != (frames, len(target_names)) or not np.isfinite(q).all():
        raise ValueError(f'无效解：{robot}/{key}')
    if (q < limits[:, 0] - 1e-5).any() or (q > limits[:, 1] + 1e-5).any():
        raise ValueError(f'关节超限：{robot}/{key}')
    dest = output / robot / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f, qpos=q.astype(np.float32, copy=False), fps=fps, joint_names=target_names,
                     model_sha256=model_sha256(robot), **extra)
            f.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return robot, frames


def main():
    parser = argparse.ArgumentParser(description='Any4HDMI → MetalBrew UMR')
    parser.add_argument('source', type=Path, help='Any4HDMI 的 G1 目录')
    parser.add_argument('--robot', choices=ROBOTS, action='append')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/any4hdmi')
    parser.add_argument('--pattern', default='*', help='匹配输出相对路径（含数据集目录）')
    parser.add_argument('--paired-with', type=Path, help='仅运行该 GMR output 目录中有对照的动作')
    parser.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument('--resume', action='store_true', help='仅用于输入、模型、对应及求解设置未变的同一批次')
    args = parser.parse_args()
    from any4hdmi_correspondence import prepare
    motions = [m for m in discover(args.source.resolve()) if fnmatch.fnmatchcase(m[1].as_posix(), args.pattern)]
    if not motions or args.workers < 1:
        parser.error('没有匹配动作或 workers 小于 1')
    jobs = []
    for robot in args.robot or ROBOTS:
        selected = motions
        if args.paired_with:
            folder = args.paired_with / robot
            keys = {p.relative_to(folder) for p in folder.rglob('*.npz')}
            selected = [m for m in motions if m[1] in keys]
            if not selected:
                parser.error(f'没有匹配的 GMR 动作：{folder}')
        pending = [m for m in selected if not args.resume or not matches_model(args.output / robot / m[1], robot)]
        if pending:
            cache = args.output / 'correspondence'
            correspondence = prepare(robot, cache)
            oak = next((m for m in pending if not m[3]), None)
            if oak:
                from any4hdmi_oakink import OakSolver
                OakSolver(robot, cache).prepare(oak[0])
            jobs.extend((robot, correspondence, args.output, m) for m in pending)
    totals = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for robot, frames in pool.map(convert, jobs, chunksize=4):
            count, length = totals.get(robot, (0, 0))
            totals[robot] = count + 1, length + frames
            if (count + 1) % 500 == 0:
                print(robot, *totals[robot], flush=True)
    print('本次写入（片段、帧）：', totals, flush=True)


if __name__ == '__main__':
    main()
