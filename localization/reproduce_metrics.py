"""Recompute Table 3 and paired effects from the archived placement records.

Run: python reproduce_metrics.py /path/to/Supplementary_Data_1.zip
Requires NumPy. Reads CSV files directly from the archive without extracting them.
"""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np


METHODS = ("pool_trim", "two_hits", "vote", "visibility", "single_owner", "full")


def rows(archive, name):
    with archive.open("paired/" + name + ".csv") as data:
        return list(csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig")))


def index(records, *fields):
    result = {}
    for row in records:
        key = tuple(row[k] for k in fields)
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = row
    return result


def xyz(records):
    return np.array([[float(r[c]) for c in "XYZ"] for r in records])


def check(label, actual, expected):
    np.testing.assert_allclose(actual, np.asarray(expected, float), atol=1e-8,
                               rtol=0, equal_nan=False, err_msg=label)


def contrast(delta, scene, draws, record):
    """Resample whole scenes and weight each retained placement equally."""
    sums = np.bincount(scene, weights=delta)
    counts = np.bincount(scene)
    sample = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(sample, [2.5, 97.5])
    values = dict(n=len(delta), gain=delta.mean(), lo=lo, hi=hi,
                  better=(delta > 1e-9).sum(), worse=(delta < -1e-9).sum(),
                  cluster_win=(sums > 1e-9).sum(), cluster_loss=(sums < -1e-9).sum())
    check(f"{record['control']} {record['outcome']}", list(values.values()),
          [record[k] for k in values])
    return values


def compare_predictions(archive, path):
    """Check the full output of localize.py against both archived runs."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = index(csv.DictReader(stream), "view_set", "scene", "asset", "method")
    expected = {}
    for group, table in (("A", "prompt_positions"), ("B", "repeat/positions")):
        for r in rows(archive, table):
            expected[group, r["scene"], r["asset"], r["method"]] = r
    if expected.keys() != actual.keys():
        raise ValueError("The scene, asset and method keys differ from the archived evaluation")
    for field in ("n", "kept", "fallback", "X", "Y", "Z", "top"):
        check(field, np.array([float(actual[k][field]) for k in expected]),
              [r[field] for r in expected.values()])
    print(f"Verified {len(expected)} rows of point counts, fallbacks and coordinates.")


def evaluate(archive, reference):
    truth = None
    if reference is not None:
        with reference.open(encoding="utf-8-sig", newline="") as data:
            truth = index(csv.DictReader(data), "view_set", "scene", "asset")
        print("Reference mode: both error vectors recomputed from XYZ and model origins.")
    else:
        print("Archive mode: A errors from dx/dy/dz, B errors from archived distances.")
    print("A-B separation is computed directly from paired coordinates in both modes.\n")

    # Keep the archive's first-seen scene order to reproduce the seeded intervals.
    first = rows(archive, "prompt_positions")
    keys = list(dict.fromkeys((r["scene"], r["asset"]) for r in first))
    ids = list(dict.fromkeys(s for s, _ in keys))
    if len(ids) != 80 or len(keys) != 768 or (truth is not None and len(truth) != 2 * len(keys)):
        raise ValueError("Expected 80 scenes and the same 768 placements in A and B")
    slot = {s: i for i, s in enumerate(ids)}
    scene = np.array([slot[s] for s, _ in keys])
    draws = np.random.default_rng(251512).integers(len(ids), size=(20000, len(ids)))
    summary = index(rows(archive, "summary"), "set", "method")
    errors, estimates, separation, effects = {}, {}, {}, {}
    for view, data, comparisons in (("A", first, "prompt_contrasts"),
                                    ("B", rows(archive, "repeat/positions"), "repeat/contrasts")):
        if truth is not None:
            expected = xyz(truth[view, s, a] for s, a in keys)
        predictions = index(data, "scene", "asset", "method")
        metrics = index(rows(archive, "prompt_rows" if view == "A" else "repeat/metrics"),
                        "scene", "asset", "method")
        if predictions.keys() != metrics.keys():
            raise ValueError(f"Unpaired predictions and metrics for set {view}")
        table = index(rows(archive, comparisons), "arm", "control", "outcome")
        if len(predictions) != len(keys) * sum(v == view for v, _ in summary):
            raise ValueError(f"Unexpected number of estimates for set {view}")
        for v, method in summary:
            if v != view:
                continue
            records = [predictions[s, a, method] for s, a in keys]
            points = estimates[v, method] = xyz(records)
            archived = [metrics[s, a, method] for s, a in keys]
            err = np.array([float(r["err"]) for r in archived])
            if v == "A":
                residuals = np.array([[float(r[k]) for k in ("dx", "dy", "dz")] for r in archived])
                from_axes = np.linalg.norm(residuals, axis=1)
                check(f"A {method} residuals", from_axes, err)
                err = from_axes
            if truth is not None:
                from_xyz = np.linalg.norm(points - expected, axis=1)
                check(f"{v} {method} coordinates", from_xyz, err)
                err = from_xyz
            errors[v, method] = err
            stats = dict(n=len(err), mae=err.mean(), median=np.median(err),
                         q95=np.percentile(err, 95), n5=(err <= 5).sum(),
                         n10=(err <= 10).sum(), fallback=sum(int(r["fallback"]) for r in records))
            if v == "B" and ("A", method) in estimates:
                separation[method] = np.linalg.norm(points - estimates["A", method], axis=1)
                stats["drift"] = separation[method].mean()
            check(f"{v} {method}", list(stats.values()), [summary[v, method][k] for k in stats])

        for control in ("pool_trim", "vote", "single_owner"):
            baseline, full = errors[view, control], errors[view, "full"]
            deltas = {"err": baseline - full,
                      "ok10": (full <= 10).astype(float) - (baseline <= 10)}
            if view == "B":
                deltas["repeat"] = separation[control] - separation["full"]
            for metric, delta in deltas.items():
                effects[view, control, metric] = contrast(
                    delta, scene, draws, table["full", control, metric])

    print(f"Table 3 | {len(keys)} paired placements in {len(ids)} scenes | distances in mm")
    print("Method             A mean   A <=10    B mean   B <=10    A-B mean")
    for method in METHODS:
        a, b = errors["A", method], errors["B", method]
        print(f"{method:17} {a.mean():7.2f} {(a <= 10).sum():8} {b.mean():9.2f}"
              f" {(b <= 10).sum():8} {separation[method].mean():11.2f}")
    print("\nPaired gains for full vs. control [95% scene-bootstrap interval]")
    print("Positive = smaller distances (mm) or higher within-10-mm rate (percentage points)")
    for (view, control, metric), result in effects.items():
        label = "A-B" if metric == "repeat" else view
        scale = 100 if metric == "ok10" else 1
        gain, lo, hi = (result[k] * scale for k in ("gain", "lo", "hi"))
        print(f"{label:3} {control:13} {metric:6} {gain:6.2f} [{lo:6.2f}, {hi:6.2f}]"
              f"  better/worse {result['better']}/{result['worse']}"
              f"  scenes improved {result['cluster_win']}")


def mask_overlap(archive):
    pixels = [r for r in rows(archive, "pixel_check") if int(r["truth"]) > 0]
    means = {}
    for row in rows(archive, "mask_summary"):
        method = row["method"]
        data = [r for r in pixels if r["method"] == method]
        iou = np.array([int(r["intersection"]) / int(r["union"]) for r in data])
        check(method, [len(iou), iou.mean()], [row["n"], row["iou"]])
        means[method] = f"{iou.mean():.4f} ({len(iou)} views)"
    print("\nMean per-view mask IoU")
    for method, value in means.items():
        print(f"{method:8} {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Supplementary Data 1 ZIP file")
    parser.add_argument("--reference", type=Path,
                        help="Per-view-set model-origin coordinates in millimetres")
    parser.add_argument("--positions", type=Path, help="Full A and B replay from localize.py")
    args = parser.parse_args()
    with ZipFile(args.archive) as source:
        if args.positions is not None:
            compare_predictions(source, args.positions)
        evaluate(source, args.reference)
        mask_overlap(source)
    print("\nAll checked statistics agree with the archived summaries.")
