import hashlib

import numpy as np
import step_export_links as cad
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps


def read_fixture(step, config, output):
    densities = config["density_g_cm3"]
    paths = list(densities)
    selected, hidden = cad.select_shell_parts(paths, config["shell_paths"])
    landmarks_config = config["landmarks"]
    owners = set(paths) | {entry["motor_path"] for entry in landmarks_config.values()}
    leaves = cad.read_shapes(step, owners)
    shapes = {owner: shape for _, owner, shape in leaves if owner}
    origin = np.asarray(config["origin_cad_mm"])
    masses, centers, tensors, triangles = [], [], [], []
    for path in paths:
        shape = shapes[path]
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        density = densities[path] * 1000
        masses.append(props.Mass() * density * 1e-9)
        centers.append(
            cad.MAP @ (np.asarray(props.CentreOfMass().Coord()) - origin) / 1000
        )
        tensor = np.array(
            [
                [props.MatrixOfInertia().Value(i, j) for j in range(1, 4)]
                for i in range(1, 4)
            ]
        )
        tensors.append(cad.MAP @ tensor @ cad.MAP.T * density * 1e-15)
        if path in selected:
            triangles.append(cad.shape_mesh_robot(shape, cad.to_robot(origin)))
    center = np.average(centers, axis=0, weights=masses)
    inertia = sum(
        t + m * (v @ v * np.eye(3) - np.outer(v, v))
        for m, v, t in zip(masses, centers - center, tensors)
    )
    mesh = np.concatenate(triangles)
    cad.write_stl(output / "base_link.STL", mesh)
    base = {
        "origin": [0, 0, 0],
        "origin_cad_mm": origin.tolist(),
        "mass": sum(masses),
        "com_link": center.tolist(),
        "inertia_com": inertia.tolist(),
        "source_paths": paths,
        "mesh_files": ["base_link.STL"],
        "mesh_origins": [[0, 0, 0]],
        "triangles": len(mesh),
        "visual_source_paths": selected,
        "hidden_source_paths": hidden,
    }
    landmarks = {}
    for side, legacy in (("left", "right"), ("right", "left")):
        for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw"):
            key = f"{legacy}_{part}_link"
            entry = landmarks_config[key]
            path = entry["motor_path"]
            point = np.asarray(entry["origin_cad_mm"])
            features = []
            edges = cad.TopExp_Explorer(shapes[path], cad.TopAbs_EDGE)
            while edges.More():
                curve = cad.BRepAdaptor_Curve(cad.TopoDS.Edge(edges.Current()))
                if curve.GetType() == cad.GeomAbs_Circle:
                    circle = curve.Circle()
                    if abs(circle.Radius() - 21) < 1e-4:
                        features.append(
                            (
                                np.asarray(circle.Location().Coord()),
                                np.asarray(circle.Axis().Direction().Coord()),
                            )
                        )
                edges.Next()
            flange, axis = min(features, key=lambda f: np.linalg.norm(f[0] - point))
            direction = cad.MAP @ axis
            if direction @ entry["axis"] < 0:
                direction = -direction
            landmarks[f"{side}_{part}_link"] = {
                "origin": (cad.MAP @ (flange - origin) / 1000).tolist(),
                "axis": direction.tolist(),
                "source": path,
                "flange_radius_mm": 21,
            }
    return base, landmarks, hashlib.sha256(step.read_bytes()).hexdigest()
