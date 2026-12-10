"""Convert UI-PRMD Kinect parent-relative joint data into absolute 3D positions.

UI-PRMD stores the waist in absolute coordinates and the other 21 joints relative to
their parent joint (Vakanski et al. 2018). The paper does not say in which FRAME the
relative offset is expressed, so two conversions are implemented:

  "world": offset is already in the world frame  -> p_child = p_parent + offset
  "local": offset is in the parent's rotated frame -> p_child = p_parent + R_parent_global @ offset
           with R_global(child) = R_global(parent) @ R_local(child), Euler order YXZ.

inspect_uiprmd.py decides which one is right (see `offset_direction_test`).
"""
import numpy as np

from .skeleton import KINECT_PARENTS, N_KINECT


def _topological_order(parents):
    order, seen = [], set()
    while len(order) < len(parents):
        for j, p in enumerate(parents):
            if j not in seen and (p == -1 or p in seen):
                order.append(j)
                seen.add(j)
    return order


def euler_yxz_to_matrix(angles_deg):
    """angles_deg: (..., 3) as (x, y, z) columns in degrees -> (..., 3, 3), R = Rz @ Rx @ Ry
    (rotate about Y, then X, then Z in the fixed frame = the paper's "YXZ" order).

    VERIFIED on the real UI-PRMD Kinect files (Dec 2026): of all 72 column-order x
    composition-order x transpose combinations, this one keeps the feet planted during deep
    squats (ankle/toe drift 2.7 cm vs 6.3 cm for the next best and 28 cm for the worst).
    See results/tables/euler_convention_check.csv.
    """
    a = np.deg2rad(angles_deg)
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    one, zero = np.ones_like(x), np.zeros_like(x)
    Rx = np.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(*x.shape, 3, 3)
    Ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(*x.shape, 3, 3)
    Rz = np.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(*x.shape, 3, 3)
    return Rz @ Rx @ Ry


def relative_to_absolute(rel_pos, rel_ang=None, mode="world", parents=KINECT_PARENTS):
    """rel_pos: (T, 22, 3) parent-relative positions (root absolute).
    rel_ang: (T, 22, 3) parent-relative Euler angles in degrees (needed for mode="local").
    Returns (T, 22, 3) absolute positions."""
    T, J, _ = rel_pos.shape
    assert J == N_KINECT, f"expected {N_KINECT} joints, got {J}"
    out = np.zeros_like(rel_pos, dtype=float)
    if mode == "world":
        for j in _topological_order(parents):
            p = parents[j]
            out[:, j] = rel_pos[:, j] if p == -1 else out[:, p] + rel_pos[:, j]
        return out
    if mode == "local":
        assert rel_ang is not None, "mode='local' needs the angles file"
        R_local = euler_yxz_to_matrix(rel_ang)          # (T, J, 3, 3)
        R_glob = np.zeros_like(R_local)
        for j in _topological_order(parents):
            p = parents[j]
            if p == -1:
                R_glob[:, j] = R_local[:, j]
                out[:, j] = rel_pos[:, j]
            else:
                R_glob[:, j] = R_glob[:, p] @ R_local[:, j]
                out[:, j] = out[:, p] + np.einsum("tab,tb->ta", R_glob[:, p], rel_pos[:, j])
        return out
    raise ValueError(f"unknown mode {mode}")
