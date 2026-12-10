import argparse
from pathlib import Path
from xml.etree import ElementTree

import os
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

# Only the dedicated timing process constrains native pools, before NumPy/MuJoCo load.
if __name__ == '__main__' and any(arg.partition('=')[0] == '--speed' for arg in sys.argv[1:]):
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'

import mujoco
import numpy as np

from any4hdmi_retarget import ROBOTS, ROOT, convert, discover, runtime, model_sha256


def load(path, names, robot):
    with np.load(path, allow_pickle=False) as data:
        if 'model_sha256' not in data or data['model_sha256'].item() != model_sha256(robot):
            raise ValueError(f'模型指纹缺失或不匹配：{path}')
        order = data['joint_names'].tolist()
        q = data['qpos']
        if set(order) != set(names) or q.shape != (len(q), len(names)) or not np.isfinite(q).all():
            raise ValueError(f'关节名、维度或数值无效：{path}')
        return q[:, [order.index(n) for n in names]], float(data['fps'])


def wrist_xyz(model, q, wrists):
    data = mujoco.MjData(model)
    result = np.empty((len(q), 2, 3))
    for i, row in enumerate(q):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        result[i] = data.xpos[wrists]
    return result


def archive_comparison(root, output):
    motions = list(discover(root / 'G1'))
    print('| 模型 | 全量配对动作 | 帧数 | 双臂关节 RMSE (°) |')
    print('|---|---:|---:|---:|')
    for robot in ROBOTS:
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets' / robot / f'{robot}.xml'))
        names = [model.joint(i).name for i in range(model.njnt)]
        arms = [i for i, name in enumerate(names) if name.startswith(('left_', 'right_'))]
        squared, frames = 0., 0
        for _, key, fps, _, _, _ in motions:
            dataset, *parts = key.parts
            folder = f'any4hdmi-{robot}-{dataset.removeprefix("any4hdmi-g1-")}'
            a, afps = load(root / robot / folder / Path(*parts), names, robot)
            b, bfps = load(output / robot / key, names, robot)
            if a.shape != b.shape or not np.allclose([afps, bfps], fps):
                raise ValueError(f'帧数或帧率不符：{key}')
            squared += np.square(a[:, arms] - b[:, arms], dtype=np.float64).sum()
            frames += len(a)
        rmse = np.rad2deg(np.sqrt(squared / (frames * len(arms))))
        print(f'| {robot} | {len(motions)} | {frames} | {rmse:.2f} |', flush=True)


def arm_features(model, q, source, dual):
    sides = ('left', 'right')
    ids = np.array([[model.body(f'{s}_{link}_link').id for link in (
        'shoulder_pitch', 'elbow', 'wrist_yaw' if source else 'wrist_pitch')] for s in sides])
    data = mujoco.MjData(model)
    positions = np.empty((len(q), 2, 3, 3))
    base = model.body('torso_link' if source else ('base_link' if dual else 'waist_pitch_link')).id
    for i, row in enumerate(q):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        positions[i] = (data.xpos[ids] - data.xpos[ids[:, :1]]) @ data.xmat[base].reshape(3, 3)
    bones = np.diff(positions, axis=2)
    lengths = np.linalg.norm(bones, axis=-1)
    units = bones / lengths[..., None]
    bend = np.rad2deg(np.arccos(np.clip((units[:, :, 0] * units[:, :, 1]).sum(axis=-1), -1, 1)))
    wrist = (units * lengths[..., None]).sum(axis=2)
    reach = wrist / lengths.sum(axis=2)[..., None]
    return bend, reach - reach[:1], units, lengths


def source_comparison(root, gmr, output):
    motions = {m[1]: m for m in discover(root)}
    src = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/g1/g1_29dof.xml'))
    for robot in ROBOTS:
        target = mujoco.MjModel.from_xml_path(str(ROOT / 'assets' / robot / f'{robot}.xml'))
        names = [target.joint(i).name for i in range(target.njnt)]
        folder = gmr / robot
        errors = np.zeros((2, 4))
        counts = np.zeros((2, 3), dtype=np.int64)
        urdf = ElementTree.parse(ROOT / 'assets' / robot / f'{robot}.urdf')
        speeds = np.array([float(urdf.find(f'joint[@name="{n}"]/limit').attrib['velocity']) for n in names])
        observations = transitions = positions = 0
        for ref in sorted(folder.rglob('*.npz')):
            key = ref.relative_to(folder)
            path, _, fps, cols, _, _ = motions[key]
            if not cols:  # OakInk2 has hand poses rather than G1 arm observations.
                continue
            with np.load(path, allow_pickle=False) as z:
                bend, travel, source_dirs, _ = arm_features(src, z['qpos'][:, cols], True, robot == ROBOTS[0])
            observations += bend.size
            transitions += (len(bend) - 1) * len(names)
            positions += len(bend) * len(names)
            for i, result in enumerate((ref, output / robot / key)):
                q, rate = load(result, names, robot)
                if len(q) != len(bend) or not np.isclose(rate, fps):
                    raise ValueError(f'源动作与输出不匹配：{result}')
                b, t, dirs, lengths = arm_features(target, q, False, robot == ROBOTS[0])
                angles = np.rad2deg(np.arccos(np.clip((dirs * source_dirs).sum(axis=-1), -1, 1)))
                offset = ((dirs - source_dirs) * lengths[..., None]).sum(axis=2)
                errors[i] += [np.abs(b - bend).sum(), 100 * np.linalg.norm(t - travel, axis=-1).sum(),
                              angles.sum() / 2, 1000 * np.linalg.norm(offset, axis=-1).sum()]
                step = np.abs(np.diff(q.astype(np.float64), axis=0))
                lo, hi = target.jnt_range.T
                counts[i] += [np.count_nonzero(step > np.deg2rad(30)),
                              np.count_nonzero((q < lo - 1e-6) | (q > hi + 1e-6)),
                              np.count_nonzero(step * rate > speeds + 1e-6)]
        metrics = ('肘弯曲角误差 (°)', '腕相对首帧位移误差 (% 臂长)', '双臂骨段方向误差 (°)', '肩相对腕位置误差 (mm)')
        for metric, (g, u) in zip(metrics, errors.T / observations):
            print(f'{robot} | {metric} | GMR {g:.3f} | UMR {u:.3f} | 误差变化 {(u/g-1)*100:+.1f}%')
        for name, (g, u), total in zip(('单步突变', '位置超限', '速度超限'), counts.T,
                                        (transitions, positions, transitions)):
            print(f'{robot} | {name} | GMR {g}/{total} ({100*g/total:.4f}%) | UMR {u}/{total} ({100*u/total:.4f}%)')


def paired(gmr, output, robot, names):
    folder = gmr / robot
    refs = sorted(folder.rglob('*.npz'))
    if not refs:
        raise ValueError(f'未找到 GMR 输出：{folder}')
    for ref in refs:
        key = ref.relative_to(folder)
        a, fps = load(ref, names, robot)
        b, rate = load(output / robot / key, names, robot)
        if not len(a) or a.shape != b.shape or not np.isclose(fps, rate):
            raise ValueError(f'帧数或帧率不符：{key}')
        yield key, a, b


def floor_geometry(model, data):
    from scipy.spatial import ConvexHull

    mujoco.mj_kinematics(model, data)
    floor = model.geom('floor').id
    if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE or model.geom_bodyid[floor] != 0:
        raise ValueError('Expected a fixed scene floor plane')
    origin = data.geom_xpos[floor].copy()
    normal = data.geom_xmat[floor].reshape(3, 3)[:, 2].copy()
    meshes = []
    for i in range(model.ngeom):
        if not ((model.geom_contype[i] & model.geom_conaffinity[floor]) or
                (model.geom_conaffinity[i] & model.geom_contype[floor])) or model.geom_bodyid[i] == 0:
            continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f'Unsupported collision geometry: {model.geom(i).name}')
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(float)
        # A linear projection takes its minimum at a hull vertex, even for concave meshes.
        meshes.append((i, vertices[ConvexHull(vertices).vertices]))
    if not meshes:
        raise ValueError('No floor-collidable body meshes')
    return origin, normal, meshes


def measure(model, data, geometry, trajectory):
    origin, normal, meshes = geometry
    hits, deepest = 0, 0.
    for row in trajectory:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        lowest = min((data.geom_xpos[i] - origin) @ normal +
                     (vertices @ (normal @ data.geom_xmat[i].reshape(3, 3))).min()
                     for i, vertices in meshes)
        hits += int(lowest < -0.010)
        deepest = max(deepest, -lowest)
    return hits, deepest * 1000


def ground_comparison(args):
    print('robot\tclip\tmethod\tframes\tframes_gt_10mm\trate_percent\tmax_depth_mm')
    for robot in ROBOTS:
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets' / robot / f'scene_{robot}.xml'))
        data = mujoco.MjData(model)
        geometry = floor_geometry(model, data)
        names = [model.joint(i).name for i in range(model.njnt)]
        totals = {method: [0, 0, 0.] for method in ('GMR', 'UMR')}
        for key, a, b in paired(args.gmr, args.output, robot, names):
            for method, q in [('GMR', a), ('UMR', b)]:
                hits, depth = measure(model, data, geometry, q)
                print(f'{robot}\t{key}\t{method}\t{len(q)}\t{hits}\t{100*hits/len(q):.4f}\t{depth:.4f}')
                t = totals[method]
                t[0] += len(q)
                t[1] += hits
                t[2] = max(t[2], depth)
        for method, (frames, hits, depth) in totals.items():
            print(f'{robot}\tALL\t{method}\t{frames}\t{hits}\t{100*hits/frames:.4f}\t{depth:.4f}')


DEFAULT_KEY = 'any4hdmi-g1-amass/ACCAD/Female1General_c3d/A5_-_pick_up_box_stageii__000000_000316.npz'


def gmr_solve(converter, q):
    # The actual GMR Converter exposes frame(), not a separate sequence solver.
    out = np.empty((len(q), converter.target.nq), dtype=np.float32)
    converter.config.update(converter.target.qpos0)
    converter.ik.active.fill(0)
    for i, row in enumerate(q):
        out[i] = converter.frame(row, max(11, converter.iterations) if i == 0 else converter.iterations)
    return out


def benchmark(robot, motion, converter, dest, rounds, output):
    path, key, fps, columns, names, _ = motion
    correspondence = output / 'correspondence' / robot / 'anchors.npz'
    umr, _, _ = runtime(robot, correspondence, False)
    with np.load(path, allow_pickle=False) as z:
        raw = z['qpos']
    def ordered(indices):
        return raw if tuple(indices) == tuple(range(raw.shape[1])) else raw[:, indices]
    uq = ordered(columns)
    gq = ordered([names.index(n) for n in converter.source_names])
    gdest = dest / 'gmr' / robot / key
    udest = dest / 'umr' / robot / key
    gjob = path, gdest, list(names), fps
    ujob = robot, correspondence, dest / 'umr', motion
    runs = [lambda: gmr_solve(converter, gq), lambda: umr.solve(uq, fps),
            lambda: converter.convert(gjob), lambda: convert(ujob)]
    # Warm every path and verify the in-memory boundary matches production output.
    g, u = runs[0](), runs[1]()
    runs[2](); runs[3]()
    for filename, expected in ((gdest, g), (udest, u)):
        with np.load(filename, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['qpos'], expected.astype(np.float32, copy=False))
    samples = [[] for _ in runs]
    for r in range(rounds):
        for i in (range(4) if r % 2 == 0 else reversed(range(4))):
            start = perf_counter()
            runs[i]()
            samples[i].append(len(raw) / (perf_counter() - start))
    print(f'{robot}: {len(raw)} frames')
    for title, values in zip(('GMR solve', 'UMR solve', 'GMR NPZ', 'UMR NPZ'), samples):
        print(f'  {title}: {median(values):.1f} FPS (rounds: {", ".join(f"{v:.1f}" for v in values)})')


def speed_comparison(args, parser):
    import platform

    if args.rounds < 3:
        parser.error('at least three rounds required')
    motion = next((m for m in discover(args.source.resolve()) if m[1] == args.motion), None)
    if motion is None or not motion[3]:
        parser.error('select a G1 qpos NPZ motion')
    sys.path.insert(0, str(args.speed.resolve()))
    from any4hdmi_retargeting.retarget import Converter
    print(f'{platform.platform()} Python {platform.python_version()} | {args.motion}', flush=True)
    with TemporaryDirectory() as tmp:
        for robot in ROBOTS:
            benchmark(robot, motion, Converter(robot, 2), Path(tmp), args.rounds, args.output)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description='按路径、关节名、帧率与 GMR 已有输出逐帧配对')
    parser.add_argument('gmr', nargs='?', type=Path, help='GMR/any4hdmi_retargeting/output')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/any4hdmi')
    parser.add_argument('--archive', type=Path, help='额外与 Any4HDMI 中两款目标的全部存档配对')
    parser.add_argument('--source', type=Path, help='Any4HDMI/G1：相对于源动作衡量两种方法')
    parser.add_argument('--ground', action='store_true', help='离线统计碰撞网格穿过场景地面的帧数与最大深度（非重定向目标）')
    parser.add_argument('--speed', type=Path, metavar='GMR_REPO', help='仅计时；需 --source，不读取已有 GMR 输出')
    parser.add_argument('--motion', type=Path, default=Path(DEFAULT_KEY), help='计时用的 G1 相对路径')
    parser.add_argument('--rounds', type=int, default=5, help='计时轮数（至少 3）')
    args = parser.parse_args()
    if args.speed:
        if not args.source or args.gmr or args.archive or args.ground:
            parser.error('--speed requires --source and is separate from offline comparisons')
        speed_comparison(args, parser)
        return
    if not args.gmr:
        parser.error('offline comparisons require the GMR output directory')
    print('| 模型 | 同源动作 | 帧数 | 双臂关节 RMSE (°) | 双腕位置均差 (cm) | 双腕位置 P95 (cm) |')
    print('|---|---:|---:|---:|---:|---:|')
    for robot in ROBOTS:
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets' / robot / f'{robot}.xml'))
        names = [model.joint(i).name for i in range(model.njnt)]
        arms = [i for i, n in enumerate(names) if n.startswith(('left_', 'right_'))]
        wrists = [model.body(side + '_wrist_pitch_link').id for side in ('left', 'right')]
        squared = 0.
        distances = []
        for _, a, b in paired(args.gmr, args.output, robot, names):
            squared += np.square(a[:, arms] - b[:, arms], dtype=np.float64).sum()
            distances.append(np.linalg.norm(wrist_xyz(model, a, wrists) - wrist_xyz(model, b, wrists), axis=2))
        d = np.concatenate(distances) * 100
        rmse = np.rad2deg(np.sqrt(squared / (len(d) * len(arms))))
        print(f'| {robot} | {len(distances)} | {len(d)} | {rmse:.2f} | {d.mean():.2f} | {np.percentile(d, 95):.2f} |')
    if args.archive:
        archive_comparison(args.archive, args.output)
    if args.source:
        source_comparison(args.source, args.gmr, args.output)
    if args.ground:
        ground_comparison(args)


if __name__ == '__main__':
    main()
