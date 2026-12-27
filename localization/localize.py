"""Replay XYZ localization from GraspNet depth, calibration and fixed binary masks."""
import argparse
import csv
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
from scipy.io import loadmat

from geometry import estimates, make_view, project


def schedule(path, split, group=None, scene=None):
    batches = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != split or (group and group != r["group"]):
                continue
            if scene and scene != r["scene"]:
                continue
            batches.setdefault((r["group"], r["scene"]), []).append(r)
    if not batches:
        raise ValueError("No matching views")
    for (group, name), rows in batches.items():
        if len({r["frame"] for r in rows}) != 4 or len(rows) != 4:
            raise ValueError(f"Expected four frames for {group} {name}")
        if len({r["assets"] for r in rows}) != 1:
            raise ValueError(f"Unstable track order for {name}")
        yield group, name, rows, rows[0]["assets"].split("|")


def calibration(camera):
    K, base, poses = [np.load(camera / name, allow_pickle=False).astype(np.float64)
                      for name in ("camK.npy", "cam0_wrt_table.npy", "camera_poses.npy")]
    return K, base, poses


def read_view(camera, folder, row, assets, K, transform):
    frame = row["frame"]
    path = camera / "depth" / (frame + ".png")
    depth = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != (720, 1280) or depth.dtype != np.uint16:
        raise ValueError(f"Unexpected RealSense depth format in {path}")
    with np.load(folder / f"{row['scene']}_{frame}.npz", allow_pickle=False) as archive:
        predictions = {asset: archive[f"r{i:02d}"] for i, asset in enumerate(assets)}
    return make_view(K, transform, depth, predictions, assets)


def reference(camera, row, transform, assets):
    """Evaluate the model origins separately, with the same table registration."""
    mat = loadmat(camera / "meta" / (row["frame"] + ".mat"))
    labels = [f"{int(i)-1:03d}" for i in mat["cls_indexes"].ravel()]
    if labels != assets or mat["factor_depth"].item() != 1000:
        raise ValueError("Check the asset order and depth units")
    origins = mat["poses"][:, 3, :].T
    return 1000 * (origins @ transform[:3, :3].T + transform[:3, 3])


def process(root, masks, batch):
    group, scene, rows, assets = batch
    camera = root / "scenes" / scene / rows[0]["camera"]
    K, base, poses = calibration(camera)
    transforms = [base @ poses[int(row["frame"])] for row in rows]
    if masks is None:
        origins = np.mean([reference(camera, r, t, assets) for r, t in zip(rows, transforms)], axis=0)
        for asset, (x, y, z) in zip(assets, origins):
            yield dict(view_set=group, scene=scene, asset=asset, X=x, Y=y, Z=z)
        return

    views = [read_view(camera, masks / group, r, assets, K, t) for r, t in zip(rows, transforms)]
    for target, asset in enumerate(assets, start=1):
        track = dict(view_set=group, scene=scene, asset=asset)
        projected = project(views, asset)
        if projected is None:
            yield dict(**track, method="no_output", n=0, kept=0)
            continue
        for result in estimates(projected, target, group):
            yield dict(**track, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="GraspNet root containing scenes/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--masks", type=Path, help="Folder containing A/ and B/ from prepare_masks.py")
    source.add_argument("--reference", action="store_true", help="Extract evaluation references only")
    parser.add_argument("--output", type=Path, required=True, help="New output CSV")
    parser.add_argument("--views", type=Path, default=Path(__file__).with_name("views.csv"))
    parser.add_argument("--split", choices=["holdout", "dev"], default="holdout")
    parser.add_argument("--group", choices=["A", "B"])
    parser.add_argument("--scene")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    batches = list(schedule(args.views, args.split, args.group, args.scene))
    columns = ["view_set", "scene", "asset"]
    columns += ["X", "Y", "Z"] if args.reference else ["method", "n", "kept", "fallback", "X", "Y", "Z", "top"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        for i, batch in enumerate(batches, start=1):
            writer.writerows(process(args.root, args.masks, batch))
            if i % 10 == 0 or i == len(batches):
                print(f"Processed {i}/{len(batches)} groups of four views", flush=True)


if __name__ == "__main__":
    main()
