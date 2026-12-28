"""Triangles and corner normals from polygons, by the rules Blender uses, so both give the same result.

A quad is split along its first and third corner unless that diagonal lies outside it. The normal at a smooth corner is
the angle-weighted sum over the smooth faces joined across edges that are not sharp and have exactly two faces.
"""

from __future__ import annotations

import numpy as np


def drop_repeating_faces(face_sizes: np.ndarray, face_vertices: np.ndarray, vertex_count: int) -> np.ndarray:
    """Per face, whether it is kept: a face that names one vertex twice is not."""
    sizes = np.asarray(face_sizes, dtype=np.int64)
    if not len(sizes):
        return np.ones(0, bool)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    distinct = np.unique(owner * np.int64(max(vertex_count, 1)) + np.asarray(face_vertices, dtype=np.int64))
    return np.bincount(distinct // np.int64(max(vertex_count, 1)), minlength=len(sizes)) == sizes


def _starts(sizes: np.ndarray) -> np.ndarray:
    return np.cumsum(sizes) - sizes


def newell_normals(points: np.ndarray, sizes: np.ndarray, corner_vertex: np.ndarray) -> np.ndarray:
    """The unit normal of every face. The sum is in single precision on purpose: Blender does the same, and double
    precision gives different normals."""
    f32 = np.float32
    sizes = np.asarray(sizes, dtype=np.int64)
    out = np.zeros((len(sizes), 3), f32)
    if not len(sizes):
        return out.astype(np.float64)
    points = np.asarray(points).astype(f32)
    starts = _starts(sizes)
    for width in np.unique(sizes):
        faces = np.flatnonzero(sizes == width)
        total = np.zeros((len(faces), 3), f32)
        previous = points[corner_vertex[starts[faces] + width - 1]]
        for k in range(int(width)):
            current = points[corner_vertex[starts[faces] + k]]
            total = (total + np.stack([(previous[:, 1] - current[:, 1]) * (previous[:, 2] + current[:, 2]),
                                       (previous[:, 2] - current[:, 2]) * (previous[:, 0] + current[:, 0]),
                                       (previous[:, 0] - current[:, 0]) * (previous[:, 1] + current[:, 1])], 1).astype(f32)).astype(f32)
            previous = current
        out[faces] = total
    length = np.sqrt((out * out).sum(1, dtype=f32)).astype(f32)
    unit = np.where(length[:, None] > 0, out / np.where(length > 0, length, f32(1))[:, None], f32(0)).astype(f32)
    unit[length == 0] = (0.0, 0.0, 1.0)
    return unit.astype(np.float64)


def _ear_clip(points: np.ndarray, ring: np.ndarray) -> list[tuple[int, int, int]]:
    """A face of five or more corners as triangles, indices into `ring`."""
    corners = points[ring]
    normal = np.zeros(3)
    for index in range(len(ring)):
        a, b = corners[index], corners[(index + 1) % len(ring)]
        normal += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    axis = int(np.argmax(np.abs(normal)))
    plane = corners[:, [index for index in range(3) if index != axis]]
    # The sign of the area tells which turn is convex.
    area = 0.0
    for index in range(len(ring)):
        x1, y1 = plane[index]
        x2, y2 = plane[(index + 1) % len(ring)]
        area += x1 * y2 - x2 * y1
    sign = 1.0 if area >= 0 else -1.0
    remaining = list(range(len(ring)))
    out: list[tuple[int, int, int]] = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
        return (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0)

    guard = 0
    while len(remaining) > 3 and guard < 4 * len(ring) ** 2:
        guard += 1
        clipped = False
        for position in range(len(remaining)):
            a, b, c = remaining[position - 1], remaining[position], remaining[(position + 1) % len(remaining)]
            if sign * cross(plane[a], plane[b], plane[c]) <= 1e-12:
                continue
            others = [plane[other] for other in remaining if other not in (a, b, c)]
            # A corner at the same place as one of the ear's is not inside it.
            if any(inside(p, plane[a], plane[b], plane[c]) for p in others
                   if not any(np.allclose(p, plane[corner]) for corner in (a, b, c))):
                continue
            out.append((a, b, c))
            remaining.pop(position)
            clipped = True
            break
        if not clipped:
            break
    if len(remaining) > 3:  # no ear found: the outline is not simple, so use a fan
        out.extend((remaining[0], remaining[index], remaining[index + 1]) for index in range(1, len(remaining) - 1))
    else:
        out.append((remaining[0], remaining[1], remaining[2]))
    return out


def _smallest_angles(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    def at(p, q, r):
        u, w = p - q, r - q
        return np.arccos(np.clip((u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-30), -1.0, 1.0))
    return np.minimum.reduce([at(b, a, c), at(a, b, c), at(a, c, b)])


def triangulate(points: np.ndarray, sizes: np.ndarray, corner_vertex: np.ndarray, beauty: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The triangles as corner indices (T, 3) and the face of each.

    `beauty` splits quads as `bmesh.ops.triangulate` does: along the diagonal with the larger smallest angle.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    if not len(sizes):
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    starts = _starts(sizes)
    parts, owners = [], []
    tri = np.flatnonzero(sizes == 3)
    if len(tri):
        parts.append(starts[tri, None] + np.array([0, 1, 2]))
        owners.append(tri)
    quad = np.flatnonzero(sizes == 4)
    if len(quad):
        first = starts[quad]
        v = [points[corner_vertex[first + k]] for k in range(4)]
        a = np.cross(v[1] - v[0], v[2] - v[0])
        b = np.cross(v[2] - v[0], v[3] - v[0])
        flip = (a * b).sum(1) < 0.0
        if beauty:
            along_02 = np.minimum(_smallest_angles(v[0], v[1], v[2]), _smallest_angles(v[0], v[2], v[3]))
            along_13 = np.minimum(_smallest_angles(v[0], v[1], v[3]), _smallest_angles(v[1], v[2], v[3]))
            flip = along_13 > along_02
        base = first[:, None]
        straight = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
        flipped = np.concatenate([base + [0, 1, 3], base + [1, 2, 3]])
        pick = np.concatenate([flip, flip])[:, None]
        parts.append(np.where(pick, flipped, straight))
        owners.append(np.concatenate([quad, quad]))
    for face in np.flatnonzero(sizes >= 5):
        ring = np.arange(starts[face], starts[face] + sizes[face])
        for a, b, c in _ear_clip(points, corner_vertex[ring]):
            parts.append(np.array([[ring[a], ring[b], ring[c]]]))
            owners.append(np.array([face]))
    triangles = np.concatenate(parts).astype(np.int64)
    owner = np.concatenate(owners).astype(np.int64)
    order = np.argsort(owner, kind="stable")
    return triangles[order], owner[order]


def component_labels(count: int, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Connected components of a graph: a label per node, equal where nodes are joined. Blender's Python has no scipy.
    """
    label = np.arange(count, dtype=np.int64)
    if not len(rows):
        return label
    rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
    while True:
        lowest = np.minimum(label[rows], label[columns])
        hooked = label.copy()
        np.minimum.at(hooked, label[rows], lowest)
        np.minimum.at(hooked, label[columns], lowest)
        while True:
            flat = hooked[hooked]
            if np.array_equal(flat, hooked):
                break
            hooked = flat
        if np.array_equal(hooked, label):
            return label
        label = hooked


def corner_normals(points: np.ndarray, sizes: np.ndarray, corner_vertex: np.ndarray, smooth: np.ndarray,
                   sharp_edges: np.ndarray | None = None) -> np.ndarray:
    """The normal at every corner. `smooth` is per face, `sharp_edges` (E, 2) are vertex pairs."""
    sizes = np.asarray(sizes, dtype=np.int64)
    count = len(corner_vertex)
    if not count:
        return np.zeros((0, 3))
    face_normal = newell_normals(points, sizes, corner_vertex)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    normals = face_normal[owner].copy()
    smooth_corner = np.asarray(smooth, dtype=bool)[owner]
    if not smooth_corner.any():
        return normals
    starts = _starts(sizes)
    following = np.arange(count) + 1
    following[starts + sizes - 1] = starts
    previous = np.arange(count) - 1
    previous[starts] = starts + sizes - 1
    here = points[corner_vertex]
    forward, backward = points[corner_vertex[following]] - here, points[corner_vertex[previous]] - here
    length = np.linalg.norm(forward, axis=1) * np.linalg.norm(backward, axis=1)
    cosine = (forward * backward).sum(1) / np.where(length > 0, length, 1.0)
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    # Two corners that share a key are across an edge, if exactly two share it.
    vertex_count = int(corner_vertex.max()) + 1
    a, b = corner_vertex.astype(np.int64), corner_vertex[following].astype(np.int64)
    key = np.minimum(a, b) * vertex_count + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    same_next = np.r_[sorted_key[1:] == sorted_key[:-1], False]
    same_before = np.r_[False, sorted_key[1:] == sorted_key[:-1]]
    two = same_next & ~same_before & ~np.r_[same_next[1:], False]
    first_at = np.flatnonzero(two)
    c, d = order[first_at], order[first_at + 1]
    joined = smooth_corner[c] & smooth_corner[d] & (key[c] == key[d])
    if sharp_edges is not None and len(sharp_edges):
        pairs = np.asarray(sharp_edges, dtype=np.int64)
        marked = np.minimum(pairs[:, 0], pairs[:, 1]) * vertex_count + np.maximum(pairs[:, 0], pairs[:, 1])
        joined &= ~np.isin(key[c], marked)
    c, d = c[joined], d[joined]
    opposite = corner_vertex[d] == corner_vertex[following[c]]  # d runs b -> a against c's a -> b
    at_a_d = np.where(opposite, following[d], d)  # d's corner at c's first vertex
    at_b_d = np.where(opposite, d, following[d])  # d's corner at c's second vertex
    rows = np.concatenate([c, following[c]])
    columns = np.concatenate([at_a_d, at_b_d])
    label = component_labels(count, rows, columns)
    weighted = face_normal[owner] * angle[:, None]
    weighted[~smooth_corner] = 0.0
    sums = np.stack([np.bincount(label, weights=weighted[:, axis], minlength=label.max() + 1) for axis in range(3)], 1)
    fan = sums[label]
    size = np.linalg.norm(fan, axis=1, keepdims=True)
    good = smooth_corner & (size[:, 0] > 1e-12)
    normals[good] = fan[good] / size[good]
    return normals
