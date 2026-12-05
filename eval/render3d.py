"""Small CPU renderer for CAD meshes, in the style of a CAD viewer.

A z-buffer rasteriser with supersampling. Shading is smooth inside each surface patch
(triangles joined by edges sharper than `crease` degrees belong to different patches),
and dark lines mark silhouettes and sharp edges.

This replaces matplotlib's mplot3d, which draws every triangle as its own 2D polygon,
sorted by mean depth. That leaves hairline seams between the long thin triangles of a CAD
tessellation, and lets far faces show through near ones.
"""

import numpy as np
import trimesh
from scipy import ndimage

KEY_LIGHT = np.array([-0.45, 0.65, 0.60]) / np.linalg.norm([-0.45, 0.65, 0.60])  # camera frame
FILL_LIGHT = np.array([0.70, -0.10, 0.70]) / np.linalg.norm([0.70, -0.10, 0.70])
HALF_VEC = (KEY_LIGHT + [0, 0, 1]) / np.linalg.norm(KEY_LIGHT + [0, 0, 1])
EDGE_RGB = np.array([0.13, 0.13, 0.15])


def camera(azim: float = 40.0, elev: float = 28.0) -> np.ndarray:
    """World -> camera rotation. Rows are x (right), y (up), z (towards the viewer).

    azim 0 / elev 0 looks along +Y, like the FRONT view of the drawing; a positive azim
    brings the RIGHT side into view and a positive elev the TOP.
    """
    a, e = np.radians(azim), np.radians(elev)
    z = np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def hex_rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def patch_labels(mesh: trimesh.Trimesh, crease: float) -> np.ndarray:
    smooth = mesh.face_adjacency[mesh.face_adjacency_angles < np.radians(crease)]
    return trimesh.graph.connected_component_labels(smooth, node_count=len(mesh.faces))


def corner_normals(mesh: trimesh.Trimesh, labels: np.ndarray) -> np.ndarray:
    """(faces, 3, 3) normals, averaged over the faces of one patch that share a vertex."""
    key = mesh.faces.astype(np.int64) * (labels.max() + 1) + labels[:, None]
    _, inv = np.unique(key.ravel(), return_inverse=True)
    acc = np.zeros((inv.max() + 1, 3))
    np.add.at(acc, inv, np.repeat(mesh.face_normals * mesh.area_faces[:, None], 3, axis=0))
    acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12
    return acc[inv].reshape(-1, 3, 3)


def rasterize(tri: np.ndarray, h: int, w: int):
    """tri: (faces, 3, 3) in pixel x, pixel y (down), depth (larger = nearer)."""
    depth = np.full((h, w), -np.inf)
    face = np.full((h, w), -1)
    bary = np.zeros((h, w, 3))
    lo = np.floor(tri[:, :, :2].min(1)).astype(int)
    hi = np.ceil(tri[:, :, :2].max(1)).astype(int)
    for i in range(len(tri)):
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = tri[i]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        xa, ya = max(lo[i, 0], 0), max(lo[i, 1], 0)
        xb, yb = min(hi[i, 0], w - 1), min(hi[i, 1], h - 1)
        if abs(area) < 1e-9 or xa > xb or ya > yb:
            continue
        X, Y = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
        b0 = ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) / area
        b1 = ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) / area
        b2 = 1.0 - b0 - b1
        z = b0 * z0 + b1 * z1 + b2 * z2
        win = (slice(ya, yb + 1), slice(xa, xb + 1))
        hit = (b0 >= -1e-7) & (b1 >= -1e-7) & (b2 >= -1e-7) & (z > depth[win])
        depth[win][hit] = z[hit]
        face[win][hit] = i
        bary[win][hit] = np.stack([b0, b1, b2], -1)[hit]
    return depth, face, bary


def render(mesh: trimesh.Trimesh, hex_color: str, radius: float, size: int = 480, ss: int = 3,
           view: np.ndarray | None = None, crease: float = 30.0, line_px: float = 1.3) -> np.ndarray:
    """RGB float image (size, size, 3) on white; the sphere of `radius` around the origin fills it."""
    R = camera() if view is None else view
    n = size * ss
    scale = 0.48 * n / radius
    p = mesh.vertices @ R.T
    pix = np.stack([n / 2 + p[:, 0] * scale, n / 2 - p[:, 1] * scale, p[:, 2]], -1)
    depth, face, bary = rasterize(pix[mesh.faces], n, n)

    labels = patch_labels(mesh, crease)
    hit = face >= 0
    nrm = np.einsum("pk,pkc->pc", bary[hit], corner_normals(mesh, labels)[face[hit]]) @ R.T
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    nrm[nrm[:, 2] < 0] *= -1  # robust to flipped triangles: light the side we see
    diffuse = 0.30 + 0.62 * np.clip(nrm @ KEY_LIGHT, 0, 1) + 0.18 * np.clip(nrm @ FILL_LIGHT, 0, 1)
    spec = 0.12 * np.clip(nrm @ HALF_VEC, 0, 1) ** 30
    tint = 0.45 * hex_rgb(hex_color) + 0.55  # lighter than the entity color, so the form reads
    img = np.ones((n, n, 3))
    img[hit] = np.clip(tint * diffuse[:, None] + spec[:, None], 0, 1)

    # lines: pixels whose neighbourhood holds two patches (or a patch and the background)
    pid = np.where(hit, labels[np.maximum(face, 0)], -1)
    k = max(2, round(line_px * ss))
    edge = ndimage.maximum_filter(pid, size=k) != ndimage.minimum_filter(pid, size=k)
    img[edge] = EDGE_RGB
    return img.reshape(size, ss, size, ss, 3).mean((1, 3))
