from OCP.BRepClass3d import BRepClass3d
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def outer_shapes(shape):
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    if not solids.More():
        yield shape
    while solids.More():
        yield BRepClass3d.OuterShell_s(TopoDS.Solid(solids.Current()))
        solids.Next()


def select_shell_parts(source_paths, shell_paths, exposed_motors=()):
    visible = [*shell_paths, *exposed_motors]
    selected = set(visible)
    if len(selected) != len(visible):
        raise ValueError("外观实例重复")
    unknown = selected.difference(source_paths)
    if unknown:
        raise ValueError(f"外观实例不属于当前连杆: {sorted(unknown)}")
    return visible, [path for path in source_paths if path not in selected]
