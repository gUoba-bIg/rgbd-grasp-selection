"""Instance-aware selection of measured surface points. Distances are in mm."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class View:
    K: np.ndarray
    rotation: np.ndarray
    camera_mm: np.ndarray
    depth: np.ndarray
    masks: dict  # Ordered track IDs mapped to (left, top, cropped bool mask).
    owner: np.ndarray


def distance(mask):
    padded = np.pad(mask.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def make_view(K, transform, depth, predictions, assets):
    """Keep track order on ties. Each asset may cover pixels owned by a rival."""
    height, width = depth.shape
    owner = np.zeros(depth.shape, dtype=np.int16)
    best = np.zeros(depth.shape, dtype=np.float32)
    masks = {}
    for index, asset in enumerate(assets, start=1):
        mask = predictions[asset]
        if mask.shape != depth.shape or mask.dtype != np.bool_:
            raise ValueError(f"Expected a full-resolution Boolean mask for {asset}")
        if not mask.any():
            continue
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        left, top = max(0, x - 4), max(0, y - 4)
        roi = np.s_[top:min(height, y+h+4), left:min(width, x+w+4)]
        cropped = mask[roi].copy()
        masks[asset] = left, top, cropped
        margin = distance(cropped)
        wins = margin > best[roi]
        owner[roi][wins] = index
        best[roi][wins] = margin[wins]
    return View(K, transform[:3, :3], 1000 * transform[:3, 3],
                depth.astype(np.float32), masks, owner)


def project(views, asset):
    """Backproject the even pixel lattice, then sample all views at nearest pixels."""
    points, sources, margins, fields = [], [], [], []
    for i, view in enumerate(views):
        field = np.full(view.depth.shape, -100, dtype=np.float32)
        fields.append(field)
        if asset not in view.masks:
            continue
        x, y, mask = view.masks[asset]
        h, w = mask.shape
        roi = np.s_[y:y+h, x:x+w]
        field[roi] = distance(mask) - distance(~mask)
        row, col = np.nonzero(mask & (view.depth[roi] > 0))
        if len(row) < 100:
            continue
        row, col = row + y, col + x
        sampled = (row % 2 == 0) & (col % 2 == 0)
        row, col = row[sampled], col[sampled]
        if not len(row):
            continue
        z = view.depth[row, col]
        K = view.K
        xyz = np.column_stack(((col - K[0, 2]) * z / K[0, 0],
                               (row - K[1, 2]) * z / K[1, 1], z))
        points.append(xyz @ view.rotation.T + view.camera_mm)
        sources.append(np.full(len(z), i))
        margins.append(field[row, col])
    if not points:
        return None

    xyz = np.concatenate(points)
    evidence = []
    for view, field in zip(views, fields):
        local = (xyz - view.camera_mm) @ view.rotation
        z = local[:, 2]
        uv = local[:, :2] * view.K.diagonal()[:2] / z[:, None] + view.K[:2, 2]
        u, v = np.rint(uv).astype(int).T
        h, w = view.depth.shape
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0)
        pixel = v.clip(0, h-1), u.clip(0, w-1)
        measured = view.depth[pixel]
        valid = inside & (measured > 0)
        evidence.append((field[pixel], measured - z, valid, inside, view.owner[pixel]))
    return (xyz, np.concatenate(sources), np.concatenate(margins),
            *(np.stack(column, axis=1) for column in zip(*evidence)))


def select(source, distance_px, residual, valid, owner, target):
    """A positive residual puts a point in front of the measured surface."""
    matches = valid & (np.abs(residual) <= 6)
    support = (matches & (owner == target)).sum(axis=1)
    opposition = (matches & (owner != target) & (owner != 0)).sum(axis=1)
    source_wins = owner[np.arange(len(source)), source] == target
    vote = (support > opposition) | ((support == opposition) & source_wins)
    outside = valid & (distance_px < -2) & (residual >= -6)
    free_space = valid & (residual > 6)
    visible = ~(outside | free_space).any(axis=1)
    return vote, visible, source_wins, ~outside.any(axis=1)


def readout(xyz, trim, directions):
    """Fit horizontal midpoints and approximate origin height above the table."""
    angles = np.arange(directions) * np.pi / directions
    unit = np.array([np.cos(angles), np.sin(angles)])
    lo, hi = np.quantile(xyz[:, :2] @ unit, [trim, 1-trim], axis=0)
    xy = (lo + hi) @ unit.T / directions
    top = np.quantile(xyz[:, 2], 0.98)
    return (*xy, top * 0.5, top)


def estimates(projected, target, group):
    xyz, src, edge, d, residual, valid, inside, owner = projected
    vote, visible, source_wins, no_outside = select(src, d, residual, valid, owner, target)
    complete = vote & visible
    raw = edge > 0
    hits = (valid & (d > 0) & (np.abs(residual) <= 6)).sum(axis=1)
    methods = {
        'axis': (raw, .02, 2),
        'pool_trim': (raw, .02, 12),
        'pool': (raw, .01, 12),
        'erode': (edge > 6, .02, 12),
        'two_hits': (hits >= 2, .005, 12),
        'hull': (((d >= -2) | ~inside).all(axis=1), .005, 12),
        'vote': (vote, .01, 12),
        'visibility': (visible, .01, 12),
        'single_owner': (visible & source_wins, .01, 12),
        'no_clearance': (no_outside & vote, .01, 12),
        'axis_full': (complete, .01, 2),
        'full': (complete, .01, 12),
    }
    if group == 'B':
        neighbors = cKDTree(xyz).query(xyz, k=13)[0][:, 1:].mean(axis=1)
        methods['sor'] = (neighbors <= neighbors.mean() + neighbors.std(), .01, 12)
        symmetric = complete & ~(valid & (np.abs(residual) > 6)).any(axis=1)
        methods['symmetric'] = (symmetric, .01, 12)

    for name, (keep, trim, count) in methods.items():
        fallback = int(keep.sum() < 32)
        if fallback:
            keep = raw
        x, y, z, top = readout(xyz[keep], trim, count)
        yield dict(method=name, n=len(keep), kept=int(keep.sum()), fallback=fallback,
                   X=x, Y=y, Z=z, top=top)
