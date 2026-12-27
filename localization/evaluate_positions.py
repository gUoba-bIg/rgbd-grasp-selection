"""Evaluate paired A/B CSVs from localize.py without Supplementary Data 1."""

import argparse
import csv
from pathlib import Path

import numpy as np

from reproduce_metrics import METHODS, index, xyz


def read(path, *extra):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = index(csv.DictReader(stream), "view_set", "scene", "asset", *extra)
    if not records or any(group not in ("A", "B") or not all(key)
                          for group, *key in records):
        raise ValueError(f"Expected nonempty A/B placement keys in {path}")
    return records


def distances(positions, reference):
    truth = read(reference)
    pred = read(positions, "method")
    keys = [(s, a) for v, s, a in truth if v == "A"]
    if set(keys) != {(s, a) for v, s, a in truth if v == "B"}:
        raise ValueError("Reference sets A and B must contain the same placements")
    for v, s, a, m in pred:
        if (v, s, a) not in truth or m == "no_output":
            raise ValueError(f"Unpaired or unavailable position: {v} {s} {a} {m}")
    for key in truth:
        for method in METHODS:
            if (*key, method) not in pred:
                raise ValueError(f"Missing position: {key} {method}")

    estimates, errors = {}, {}
    for view in ("A", "B"):
        target = xyz(truth[view, s, a] for s, a in keys)
        for method in METHODS:
            p = xyz(pred[view, s, a, method] for s, a in keys)
            if not (np.isfinite(p).all() and np.isfinite(target).all()):
                raise ValueError(f"Non-finite coordinates: {view} {method}")
            estimates[view, method] = p
            errors[view, method] = np.linalg.norm(p - target, axis=1)
    for method in METHODS:
        displacement = estimates["A", method] - estimates["B", method]
        errors["A-B", method] = np.linalg.norm(displacement, axis=1)
    return keys, errors


def report(keys, errors):
    # Maintain the first-seen order in the reference, shared by all draws.
    scenes = list(dict.fromkeys(s for s, _ in keys))
    print(f"{len(keys)} paired placements in {len(scenes)} scenes | distances in mm")
    print("Method             A mean   A <=10    B mean   B <=10    A-B mean")
    for method in METHODS:
        a, b = errors["A", method], errors["B", method]
        print(f"{method:17} {a.mean():7.2f} {(a <= 10).sum():8} {b.mean():9.2f}"
              f" {(b <= 10).sum():8} {errors['A-B', method].mean():11.2f}")
    if len(scenes) < 2:
        print("Scene-bootstrap intervals require more than one scene.")
        return
    slots = {s: i for i, s in enumerate(scenes)}
    scene = np.array([slots[s] for s, _ in keys])
    draws = np.random.default_rng(251512).integers(len(scenes), size=(20000, len(scenes)))
    denominators = np.bincount(scene)[draws].sum(axis=1)
    print("\nTrimmed pooling minus full, mm [95% paired scene-bootstrap interval]")
    for label in ("A", "B", "A-B"):
        delta = errors[label, "pool_trim"] - errors[label, "full"]
        totals = np.bincount(scene, weights=delta)
        sample = totals[draws].sum(axis=1) / denominators
        lo, hi = np.percentile(sample, [2.5, 97.5])
        print(f"{label:3}  {delta.mean():.2f} [{lo:.2f}, {hi:.2f}]")


def plot(errors, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = [("pool_trim", "Trimmed pooling", "#99502B", "--"),
              ("full", "Votes + visibility", "#006B83", "-")]
    end = max(20, 1.06 * max(errors[g, m].max() for g in ("A", "B", "A-B")
                             for m, *_ in styles))
    ticks = [x for x in (0, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if x <= end]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.05), sharey=True)
    for ax, group, title in zip(axes, ("A", "B", "A-B"),
                               ("Set A", "Set B", "A–B separation")):
        for method, label, color, line in styles:
            x = np.sort(errors[group, method])
            y = np.arange(x.size + 1) * (100 / x.size)
            ax.step(np.r_[0, x, end], np.r_[y, 100], where="post",
                    label=label, color=color, linestyle=line, linewidth=1.9)
        if group != "A-B":
            ax.axvline(10, color="#747C85", linewidth=1, linestyle=":", zorder=0)
        ax.set_title(title, fontweight="bold", pad=9)
        ax.set_xscale("symlog", linthresh=5, linscale=0.65)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks)
        ax.set_xlim(0, end)
        ax.set_ylim(0, 102)
        ax.set_xlabel("Model-origin error (mm)" if group != "A-B" else "Distance (mm)")
        ax.grid(axis="y", color="#DEE4E7", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Cumulative share of placements (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=250, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True, help="Paired XYZ predictions")
    parser.add_argument("--reference", type=Path, required=True, help="Paired model origins")
    parser.add_argument("--plot", type=Path, help="Optional PNG output (requires Matplotlib)")
    args = parser.parse_args()
    if args.plot and args.plot.suffix.lower() != ".png":
        parser.error("--plot must name a PNG file")
    placement_keys, measures = distances(args.positions, args.reference)
    report(placement_keys, measures)
    if args.plot:
        plot(measures, args.plot)
