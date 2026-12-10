import argparse
import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import mapbox_earcut
import numpy as np
import shapely
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.collections import Sequence_TDF_Label
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from shapely.geometry import Polygon
from shell_parts import outer_shapes, select_shell_parts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATERIALS = ROOT.parent / "S8总装_materials.json"
NODES = json.loads(MATERIALS.read_bytes())["nodes"]
ARM_PARTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_yaw",
    "wrist_pitch",
)
ELBOW_MOTOR = "单实体DM-J6216P-2EC模型_20260911:3"
CROSS = "/S7腰部:1/十字轴系:1/十字轴本轴:1"
CAD_ORIGIN = np.array([NODES[CROSS]["own"]["com_mm"][0], 0, -400.0])
MAP = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])


def get_name(label):
    value = TDataStd_Name()
    return (
        value.Get().ToExtString()
        if label.FindAttribute(TDataStd_Name.GetID_s(), value)
        else "?"
    )


def read_shapes(step, owners=None):
    if owners is None:
        owners = {p for p, n in NODES.items() if p != "/" and n["own"]}
    root_names = {p.split("/")[1] for p in owners}
    document = TDocStd_Document(TCollection_ExtendedString(ROOT.name))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP Reading Failed: {step}")
    reader.Transfer(document)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    leaves = []

    def walk(label, location, parent_path, inherited):
        accumulated = location.Multiplied(tool.GetLocation_s(label))
        target = label
        if tool.IsReference_s(label):
            target = TDF_Label()
            tool.GetReferredShape_s(label, target)
        name = get_name(label)
        path = parent_path + "/" + (get_name(target) if name == "?" else name)
        source_path = next(
            (
                candidate
                for candidate in owners
                if candidate != "/" and path.endswith(candidate)
            ),
            None,
        )
        owner = source_path if source_path else inherited
        if tool.IsAssembly_s(target):
            children = Sequence_TDF_Label()
            tool.GetComponents_s(target, children)
            for index in range(1, children.Length() + 1):
                walk(children.Value(index), accumulated, path, owner)
            return
        shape = tool.GetShape_s(target)
        shape = shape.Located(accumulated.Multiplied(shape.Location()))
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        if not box.IsVoid():
            leaves.append(
                (
                    "/"
                    + "/".join(
                        path.split("/")[
                            next(
                                i
                                for i, part in enumerate(path.split("/"))
                                if part in root_names
                            ) :
                        ]
                    ),
                    owner,
                    shape,
                )
            )

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for index in range(1, roots.Length() + 1):
        walk(roots.Value(index), TopLoc_Location(), "", None)
    return leaves


def planar_face_mesh(face, origin_robot):
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() != GeomAbs_Plane:
        raise ValueError("Could not triangulate non-platform curve")
    plane = surface.Plane()
    center = plane.Location()
    center = np.array([center.X(), center.Y(), center.Z()])
    directions = [plane.XAxis().Direction(), plane.YAxis().Direction()]
    axes = np.array([[v.X(), v.Y(), v.Z()] for v in directions])
    outer = BRepTools.OuterWire_s(face)
    wires = []
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        wires.append(TopoDS.Wire(explorer.Current()))
        explorer.Next()
    wires.sort(key=lambda wire: not wire.IsSame(outer))
    vertices, ends = [], []
    for wire in wires:
        explorer = BRepTools_WireExplorer(wire, face)
        while explorer.More():
            edge = explorer.Current()
            curve = BRepAdaptor_Curve(edge)
            sampler = GCPnts_QuasiUniformDeflection(curve, 0.005)
            points = [sampler.Value(i) for i in range(1, sampler.NbPoints() + 1)]
            if edge.Orientation() == TopAbs_REVERSED:
                points.reverse()
            vertices.extend(
                [[point.X(), point.Y(), point.Z()] for point in points[:-1]]
            )
            explorer.Next()
        ends.append(len(vertices))
    vertices = np.asarray(vertices)
    planar = np.ascontiguousarray((vertices - center) @ axes.T)
    rings = np.split(planar, ends[:-1])
    polygon = Polygon(rings[0], rings[1:]).buffer(0)
    polygons = [polygon] if polygon.geom_type == "Polygon" else list(polygon.geoms)
    pieces = []
    for polygon in polygons:
        rings = [np.asarray(polygon.exterior.coords)[:-1]] + [
            np.asarray(ring.coords)[:-1] for ring in polygon.interiors
        ]
        points = np.concatenate(rings)
        ends = np.cumsum([len(ring) for ring in rings], dtype=np.uint32)
        indices = mapbox_earcut.triangulate_float64(points, ends).reshape(-1, 3)
        pieces.append(points[indices])
    uv_triangles = np.concatenate(pieces)
    planar = uv_triangles.reshape(-1, 2)
    vertices = planar @ axes + center
    indices = np.arange(len(vertices)).reshape(-1, 3)
    a, b, c = planar[indices].transpose(1, 0, 2)
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, properties)
    if abs(np.abs(signed).sum() / 2 - properties.Mass()) > max(
        0.1, properties.Mass() * 0.002
    ):
        raise ValueError(
            f"Field-bound trigonometric area inconsistent: {np.abs(signed).sum() / 2}, {properties.Mass()}, rings={ends}"
        )
    reverse = signed < 0 if face.Orientation() != TopAbs_REVERSED else signed > 0
    indices[reverse] = indices[reverse][:, [0, 2, 1]]
    points = np.array([to_robot(point) for point in vertices]) - origin_robot
    return points[indices]


def shape_mesh_robot(shape, origin_robot):
    triangles = []
    for shell in outer_shapes(shape):
        merged = ShapeUpgrade_UnifySameDomain(shell, True, True, False)
        merged.SetLinearTolerance(1e-5)
        merged.SetAngularTolerance(1e-6)
        merged.Build()
        triangles.append(surface_mesh_robot(merged.Shape(), origin_robot))
    return np.concatenate(triangles)


def trimmed_surface_mesh(face, origin_robot):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = props.Mass()
    if abs(area) < 1e-10:
        return np.empty((0, 3, 3))
    surface = BRepAdaptor_Surface(face)
    outer = BRepTools.OuterWire_s(face)
    rings = []
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        wire = TopoDS.Wire(explorer.Current())
        edges = BRepTools_WireExplorer(wire, face)
        points = []
        while edges.More():
            edge = edges.Current()
            curve = BRepAdaptor_Curve2d(edge, face)
            parameters = np.linspace(curve.FirstParameter(), curve.LastParameter(), 129)
            if edge.Orientation() == TopAbs_REVERSED:
                parameters = parameters[::-1]
            points.extend(curve.Value(t).Coord() for t in parameters[:-1])
            edges.Next()
        rings.append((wire.IsSame(outer), points))
        explorer.Next()
    rings.sort(key=lambda ring: not ring[0])
    region = Polygon(rings[0][1], [points for _, points in rings[1:]]).buffer(0)
    u0, v0, u1, v1 = region.bounds
    for n in (32, 64, 128):
        us, vs = np.linspace(u0, u1, n + 1), np.linspace(v0, v1, n // 4 + 1)
        cells = shapely.box(us[:-1, None], vs[:-1], us[1:, None], vs[1:])
        patches = shapely.intersection(cells.ravel(), region)
        facets = shapely.get_parts(shapely.constrained_delaunay_triangles(patches))
        uv = shapely.get_coordinates(facets).reshape(-1, 4, 2)[:, :3]
        xyz = np.array(
            [surface.Value(*point).Coord() for point in uv.reshape(-1, 2)]
        ).reshape(-1, 3, 3)
        centers = np.array([surface.Value(*point).Coord() for point in uv.mean(axis=1)])
        ab, ac = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
        sizes = np.linalg.norm(np.cross(ab, ac), axis=1)
        if (
            abs(sizes.sum() / 2 - area) <= max(1e-7, area * 0.002)
            and np.linalg.norm(centers - xyz.mean(axis=1), axis=1).max() <= 0.1
        ):
            a, b, c = uv.transpose(1, 0, 2)
            signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
                c[:, 0] - a[:, 0]
            )
            reverse = (
                signed > 0 if face.Orientation() == TopAbs_REVERSED else signed < 0
            )
            xyz[reverse] = xyz[reverse][:, [0, 2, 1]]
            return (xyz[sizes > 1e-14] - CAD_ORIGIN) @ MAP.T / 1000 - origin_robot
    raise ValueError(f"曲面离散误差超限 {area=} {sizes.sum()/2=}")


def surface_mesh_robot(shape, origin_robot):
    linear, angular = 0.1, 0.3
    BRepMesh_IncrementalMesh(shape, linear, False, angular, False)
    triangles = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if (
            triangulation is None
            and BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane
        ):
            triangles.append(planar_face_mesh(face, origin_robot))
            explorer.Next()
            continue
        if triangulation is None:
            properties = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, properties)
            area = properties.Mass()
            u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
            if u1 - u0 >= 2 * math.pi - 0.01:
                u0, u1 = 0, 2 * math.pi
            rebuilt = BRepBuilderAPI_MakeFace(
                BRep_Tool.Surface_s(face), u0, u1, v0, v1, 1e-7
            ).Face()
            rebuilt.Orientation(face.Orientation())
            BRepGProp.SurfaceProperties_s(rebuilt, properties)
            if abs(properties.Mass() - area) <= max(1e-7, area * 1e-8):
                BRepMesh_IncrementalMesh(rebuilt, linear, False, angular, False)
                triangulation = BRep_Tool.Triangulation_s(rebuilt, location)
            if triangulation is None:
                triangles.append(trimmed_surface_mesh(face, origin_robot))
                explorer.Next()
                continue
        transform = location.Transformation()
        vertices = np.empty((triangulation.NbNodes(), 3))
        for index in range(1, triangulation.NbNodes() + 1):
            point = triangulation.Node(index).Transformed(transform)
            vertices[index - 1] = (
                to_robot([point.X(), point.Y(), point.Z()]) - origin_robot
            )
        indices = (
            np.array(
                [
                    triangulation.Triangle(index).Get()
                    for index in range(1, triangulation.NbTriangles() + 1)
                ]
            )
            - 1
        )
        if face.Orientation() == TopAbs_REVERSED:
            indices = indices[:, [0, 2, 1]]
        triangles.append(vertices[indices])
        explorer.Next()
    return np.concatenate(triangles)


def write_stl(path, triangles):
    records = np.zeros(
        len(triangles),
        dtype=np.dtype(
            [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
        ),
    )
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    lengths = np.linalg.norm(normals, axis=1)
    np.divide(normals, lengths[:, None], out=normals, where=lengths[:, None] > 0)
    records.getfield(np.dtype(("<f4", (3,))), 0)[:] = normals
    records.getfield(np.dtype(("<f4", (3, 3))), 12)[:] = triangles
    with path.open("wb") as output:
        output.write(bytes(80))
        output.write(struct.pack("<I", len(records)))
        output.write(records.tobytes())


def geometry_facts(shapes):
    facts = []
    for path, owner, shape in shapes:
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, properties)
        center = properties.CentreOfMass()
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        circles = set()
        explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        while explorer.More():
            curve = BRepAdaptor_Curve(TopoDS.Edge(explorer.Current()))
            if curve.GetType() == GeomAbs_Circle:
                circle = curve.Circle()
                point, direction = circle.Location(), circle.Axis().Direction()
                if circle.Radius() > 1:
                    circles.add(
                        tuple(
                            round(value, 8)
                            for value in (
                                circle.Radius(),
                                point.X(),
                                point.Y(),
                                point.Z(),
                                direction.X(),
                                direction.Y(),
                                direction.Z(),
                            )
                        )
                    )
            explorer.Next()
        material = NODES[owner]["own"]
        facts.append(
            {
                "path": path,
                "owner": owner,
                "link": classify(owner),
                "volume_mm3": properties.Mass(),
                "com_mm": [center.X(), center.Y(), center.Z()],
                "bbox_cad_mm": np.array(
                    [box.CornerMin().Coord(), box.CornerMax().Coord()]
                ).tolist(),
                "mass_kg": material["mass_kg"],
                "density_kg_m3": material["mass_kg"] / (properties.Mass() * 1e-9),
                "circles": sorted(circles),
            }
        )
    return facts


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def to_robot(point):
    return MAP @ (np.asarray(point) - CAD_ORIGIN) / 1000


def classify(path):
    clean = path.replace("(镜像)", "")
    _, root, section, *parts = clean.split("/")
    if root.startswith("S7.2右臂总装"):
        side = "left" if "(镜像)" in path.split("/")[1] else "right"
        stage = section[1]
        if section.startswith("J1固定"):
            return "waist_pitch_link"
        if stage == "4" and parts == [ELBOW_MOTOR]:
            part = "shoulder_yaw"
        elif stage != "5":
            part = ARM_PARTS[int(stage) - 1]
        elif "执行器:1" in parts:
            part = "wrist_pitch"
        elif "J7:1" in parts:
            part = "wrist_yaw"
        else:
            part = "wrist_roll"
        return f"{side}_{part}_link"
    if root.startswith("S8头部相机支架"):
        if section == "S8新yaw固定:1":
            return "waist_pitch_link"
        return "head_yaw_link" if section == "S8新yaw运动:1" else "head_pitch_link"
    if root == "S7腰部:1":
        if section == "暂用转接底座:1":
            return "base_link"
        if section == "运动部分:1":
            return "waist_pitch_link"
        if "/\u4e0b\u534a\u90e8\u5206:1/" in clean:
            return (
                "base_link"
                if "\u5355\u5b9e\u4f53DM 6248P:3" in clean
                or "YAW\u8f74\u9650\u4f4d:1" in clean
                else "waist_yaw_link"
            )
        if "/\u5341\u5b57\u8f74\u7cfb:1/" in clean:
            leaf = clean.rsplit("/", 1)[-1]
            owners = {
                "8X16X6\u8f74\u627f:1": "waist_pitch_link",
                "8X16X6\u8f74\u627f:2": "waist_pitch_link",
                "CBDBR8-5\u9500\u8f74\u87ba\u4e1d:2": "waist_pitch_link",
                "\u5b9a\u5236\u78c1\u94c1\u87ba\u4e1d:1": "waist_pitch_link",
                "8X16X6\u8f74\u627f:5": "waist_yaw_link",
                "8X16X6\u8f74\u627f:6": "waist_yaw_link",
                "CBDBR8-5\u9500\u8f74\u87ba\u4e1d:5": "waist_yaw_link",
                "\u5b9a\u5236\u78c1\u94c1\u87ba\u4e1d:2": "waist_yaw_link",
            }
            return owners.get(leaf, "waist_roll_link")
        return "waist_pitch_link"
    if root == "壳体:1":
        if section == "S8 贴骨分体颈罩:1":
            return "head_yaw_link"
        if "手壳" in section:
            side = "right" if "右" in section else "left"
            for name, link in (
                ("小臂靠手腕", "wrist_roll"),
                ("小臂靠肘", "elbow"),
                ("大臂肘部", "shoulder_yaw"),
                ("大臂肩部", "shoulder_roll"),
                ("肩部", "shoulder_pitch"),
            ):
                if name in path:
                    return f"{side}_{link}_link"
        return "waist_pitch_link"
    if root == "胸腔:1":
        return "waist_pitch_link"
    raise ValueError(f"未分配零件 {path}")


def find(root, *markers):
    (path,) = (
        path
        for path, node in NODES.items()
        if node["own"]
        and path.startswith(root)
        and all(marker in path.replace("(镜像)", "") for marker in markers)
    )
    return path


def transform(path):
    return np.asarray(NODES[path]["instance_to_root_mm"])


def joint_data(facts):
    origins = {"base_link": CAD_ORIGIN}
    axes = {}
    sources = {}

    def set_joint(key, point, axis, sign, path):
        axis = MAP @ np.asarray(axis)
        if axis @ sign < 0:
            axis = -axis
        origins[key] = np.asarray(point)
        axes[key] = axis / np.linalg.norm(axis)
        sources[key] = path

    def motor(key, path, sign, offset, radius=None):
        matrix = transform(path)
        origin, axis = matrix[:3, 3], matrix[:3, 1]
        target = origin + offset * axis
        if radius is not None:
            circles = [
                circle
                for circle in facts[path]["circles"]
                if abs(circle[0] - radius) < 1e-4
                and abs(np.dot(circle[4:7], axis)) > 0.999
                and np.linalg.norm(np.cross(np.asarray(circle[1:4]) - origin, axis))
                < 0.01
            ]
            if circles:
                target = min(circles, key=lambda c: np.linalg.norm(c[1:4] - target))[
                    1:4
                ]
        set_joint(key, target, axis, sign, path)

    motor(
        "waist_yaw_link",
        find("/S7腰部:1/下半部分:1/", "单实体DM 6248P:3"),
        [0, 0, 1],
        0,
    )
    center = facts[CROSS]["com_mm"]
    set_joint("waist_roll_link", center, [0, -1, 0], [1, 0, 0], CROSS)
    set_joint("waist_pitch_link", center, [1, 0, 0], [0, 1, 0], CROSS)
    for side, suffix in (("right", ""), ("left", "(镜像)")):
        prefix = f"/S7.2右臂总装{suffix}:1/"
        for part, section, sign, extra in (
            ("shoulder_pitch", "J1固定部分", [0, 1, 0], ""),
            ("shoulder_roll", "J1运动部分", [1, 0, 0], ""),
            ("shoulder_yaw", "J2运动部分", [0, 0, 1], ""),
            ("elbow", "J4运动部分", [0, 1, 0], ELBOW_MOTOR),
            ("wrist_roll", "J4运动部分", [1, 0, 0], "J5电机固定模块"),
        ):
            motor(
                f"{side}_{part}_link",
                find(prefix, section, "单实体DM-J6216P", extra),
                sign,
                65.85157895,
                21,
            )
        pitch = find(prefix, "/J7:1/", "单实体4310")
        motor(f"{side}_wrist_pitch_link", pitch, [0, 1, 0], 0, 17.4)
        bearing = find(prefix, "/J6:", "20X27X4轴承:1")
        circle = min(
            (c for c in facts[bearing]["circles"] if abs(c[0] - 10) < 1e-4),
            key=lambda c: c[3],
        )
        set_joint(
            f"{side}_wrist_yaw_link", circle[1:4], circle[4:7], [0, 0, 1], bearing
        )

    head = "/S8头部相机支架(含T1头壳改造):1/"
    plate = find(head, "/S8新yaw运动:1/", "S8yawpitch连接底板:1")
    bore = min(
        (c for c in facts[plate]["circles"] if abs(c[0] - 17) < 1e-4),
        key=lambda c: c[3],
    )
    set_joint("head_yaw_link", bore[1:4], bore[4:7], [0, 0, 1], plate)
    motor(
        "head_pitch_link",
        find(head, "/S8新pitch:3/", "单实体4310"),
        [0, 1, 0],
        0,
        17.4,
    )
    return origins, axes, sources


def link_properties(paths, origin):
    parts = [NODES[path]["own"] for path in paths]
    masses = np.asarray([part["mass_kg"] for part in parts])
    points = np.asarray([to_robot(part["com_mm"]) for part in parts])
    xx, yy, zz, xy, xz, yz = np.asarray([p["inertia_kg_m2"] for p in parts]).T
    tensors = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]).transpose(2, 0, 1)
    center = np.average(points, axis=0, weights=masses)
    delta = points - center
    inertia = MAP @ tensors.sum(axis=0) @ MAP.T + (
        np.eye(3) * np.sum(masses * np.sum(delta**2, axis=1))
        - (delta.T * masses) @ delta
    )
    return {
        "origin": to_robot(origin).tolist(),
        "origin_cad_mm": origin.tolist(),
        "mass": float(masses.sum()),
        "com_link": (center - to_robot(origin)).tolist(),
        "inertia_com": inertia.tolist(),
        "inertia_eigenvalues": np.linalg.eigvalsh(inertia).tolist(),
        "nparts": len(paths),
        "source_paths": paths,
    }


def sensor_frames(facts, materials, mapping, origin, links):
    cameras, hands = {}, {}

    def local(point, parent):
        return mapping @ (point - origin) / 1000 - links[parent]["origin"]

    def camera(name, parent, point, forward, left, source):
        forward = mapping @ forward
        left = mapping @ left
        forward /= np.linalg.norm(forward)
        left -= np.dot(left, forward) * forward
        left /= np.linalg.norm(left)
        cameras[name] = {
            "parent": parent,
            "position_m": local(point, parent).tolist(),
            "basis": np.column_stack((forward, left, np.cross(forward, left))).tolist(),
            "source": source,
        }

    for side in ("right", "left"):
        parent = f"{side}_wrist_pitch_link"
        (hand,) = (
            path for path in links[parent]["source_paths"] if "Wuji Hand" in path
        )
        hands[side] = {
            "parent": parent,
            "position_m": local(
                np.asarray(materials[hand]["instance_to_root_mm"])[:3, 3], parent
            ).tolist(),
            "source": hand,
        }
        (bracket,) = (
            fact
            for fact in facts
            if fact["link"] == parent and "相机架" in fact["owner"]
        )
        holes = np.asarray(
            [c for c in bracket["circles"] if c[0] == 2.5 and abs(c[5]) > 0.9]
        )
        front = holes[holes[:, 2] < holes[:, 2].mean()]
        lower, upper = front[np.argsort(front[:, 3]), 1:4]
        forward = front[0, 4:7] * -np.sign(front[0, 5])
        left = np.cross(upper - lower, forward)
        camera(
            f"{side}_wrist_camera",
            parent,
            (lower + upper) / 2 + 3 * forward,
            forward,
            left,
            bracket["owner"],
        )
    (module,) = (fact for fact in facts if "/DV89相机:" in fact["owner"])
    lens = min((c for c in module["circles"] if c[0] == 5.2), key=lambda c: c[2])
    camera(
        "head_camera",
        "head_pitch_link",
        np.array(lens[1:4]),
        np.array(lens[4:7]),
        np.array([1.0, 0.0, 0.0]),
        module["owner"],
    )
    cameras["head_camera"].update(
        projection="equidistant", horizontal_fov_deg=210, calibrated=False
    )
    return cameras, hands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=Path)
    args = parser.parse_args()
    print("读取 STEP 装配", flush=True)
    shapes = read_shapes(args.step)
    print(f"读取 {len(shapes)} 个 STEP 叶节点", flush=True)
    expected = {path for path, node in NODES.items() if node["own"]}
    geometry_only = [path for path, owner, _ in shapes if owner is None]
    matched = [entry for entry in shapes if entry[1] is not None]
    by_path = {owner: shape for _, owner, shape in matched}
    missing = expected - by_path.keys()
    if missing or len(by_path) != len(matched):
        raise ValueError(f"STEP 与材料实例不唯一对应，缺少 {sorted(missing)}")
    facts = {part["owner"]: part for part in geometry_facts(matched)}
    shell_parts = json.loads((HERE / "shell_parts.json").read_bytes())
    origins, axes, sources = joint_data(facts)
    groups = defaultdict(list)
    for path, fact in facts.items():
        groups[fact["link"]].append(path)
    links = {}
    for name in sorted(origins, key=lambda key: key != "head_pitch_link"):
        origin = origins[name]
        paths = groups.pop(name)
        data = link_properties(paths, origin)
        mesh_origin = to_robot(origin)
        motors = shell_parts["exposed_motors"].get(name, [])
        if name in shell_parts["complete_links"]:
            visible = [path for path in paths if path not in motors]
        else:
            visible = shell_parts["shells"][name]
        selected, hidden = select_shell_parts(paths, visible, motors)
        filename = f"{name}.STL"
        data.update(
            visual_source_paths=selected,
            exposed_motor_paths=motors,
            hidden_source_paths=hidden,
            mesh_files=[],
            mesh_origins=[],
            triangles=0,
        )
        links[name] = data
        if not selected:
            (ROOT / "meshes" / filename).unlink(missing_ok=True)
            continue
        parts = [shape_mesh_robot(by_path[path], mesh_origin) for path in selected]
        triangles = np.concatenate(parts)
        write_stl(ROOT / "meshes" / filename, triangles)
        data["mesh_files"] = [filename]
        data["mesh_origins"] = [[0, 0, 0]]
        points = triangles.reshape(-1, 3)
        bounds = np.asarray([facts[path]["bbox_cad_mm"] for path in paths])
        cad_box = np.array([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])
        corners = np.array(np.meshgrid(*cad_box.T)).reshape(3, -1).T
        corners = (corners - origin) @ MAP.T / 1000
        step_bounds = np.array([corners.min(axis=0), corners.max(axis=0)])
        mesh_bounds = np.array([points.min(axis=0), points.max(axis=0)])
        data.update(
            triangles=len(triangles),
            bbox_step_local_m=step_bounds.tolist(),
            bbox_mesh_local_m=mesh_bounds.tolist(),
            bbox_max_error_m=float(np.max(np.abs(mesh_bounds - step_bounds))),
        )
        links[name] = data
        print(f"{name}  {len(paths)} 件  {len(triangles)} 面", flush=True)
    if groups:
        raise ValueError(f"缺少连杆定义 {sorted(groups)}")
    cameras, hands = sensor_frames(list(facts.values()), NODES, MAP, CAD_ORIGIN, links)
    with args.step.open("rb") as stream:
        step_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    dump(
        HERE / "links.json",
        {
            "metadata": {
                "step": args.step.name,
                "step_sha256": step_hash,
                "dynamics": MATERIALS.name,
                "materials_sha256": hashlib.sha256(MATERIALS.read_bytes()).hexdigest(),
                "coordinate_map": MAP.tolist(),
                "cad_origin_mm": CAD_ORIGIN.tolist(),
                "source_mass_kg": NODES["/"]["subtree"]["mass_kg"],
                "generated_mass_kg": sum(link["mass"] for link in links.values()),
                "represented_material_nodes": len(expected),
                "geometry_only_paths": geometry_only,
                "visual_mesh": "腰部三个连杆导出全部实例，其余按外装件和外露电机清单输出。质量属性包含连杆全部实例。",
                "mass_accounting": "sum_nodes_own_only",
            },
            "cameras": cameras,
            "hand_mounts": hands,
            "joint_axes_robot": {key: axis.tolist() for key, axis in axes.items()},
            "joint_sources": sources,
            "links": links,
        },
    )


if __name__ == "__main__":
    main()
