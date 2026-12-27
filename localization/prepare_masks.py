"""Generate box-prompted MobileSAM masks for the GraspNet RealSense view sets.

Each NPZ contains one full-resolution Boolean array per asset in views.csv
order. An object with no visible label keeps its slot as an all-false mask.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


CHECKPOINT_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
SEED = 2026112911
FRAME_SHAPE = (720, 1280)


def load_predictor(checkpoint):
    import torch
    from mobile_sam import SamPredictor, sam_model_registry

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Expected the MobileSAM ViT-T checkpoint specified in the protocol.")
    if not torch.cuda.is_available():
        raise RuntimeError("The reference inference configuration requires CUDA.")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = sam_model_registry["vit_t"](checkpoint=str(checkpoint))
    return SamPredictor(model.cuda().eval().requires_grad_(False))


def visible_boxes(labels, assets):
    """Return inclusive XYXY bounds across all visible fragments of each instance."""
    label_ids = [int(asset) + 1 for asset in assets]
    if len(set(label_ids)) != len(label_ids) or not set(np.unique(labels)) <= {0, *label_ids}:
        raise ValueError("Inconsistent instance identities in the label image and views.csv.")
    boxes = {}
    for i, label_id in enumerate(label_ids):
        y, x = np.nonzero(labels == label_id)
        if x.size:
            boxes[i] = [x.min(), y.min(), x.max(), y.max()]
    return boxes


def predict_frame(predictor, root, row):
    import torch

    camera = root / "scenes" / row["scene"] / row["camera"]
    filename = row["frame"] + ".png"
    assets = row["assets"].split("|")
    with Image.open(camera / "label" / filename) as image:
        labels = np.array(image)
    with Image.open(camera / "rgb" / filename) as image:
        rgb = np.array(image.convert("RGB"))
    if labels.shape != FRAME_SHAPE or rgb.shape != (*FRAME_SHAPE, 3):
        raise ValueError(f"Unexpected image size for {camera} / {filename}")

    boxes = visible_boxes(labels, assets)
    masks = {f"r{i:02d}": np.zeros(FRAME_SHAPE, dtype=bool) for i in range(len(assets))}
    if not boxes:
        return masks

    with torch.inference_mode():
        predictor.set_image(rgb, image_format="RGB")
        bounds = np.asarray(list(boxes.values()), dtype=np.float32)
        transformed = predictor.transform.apply_boxes(bounds, predictor.original_size)
        prompts = torch.as_tensor(transformed, dtype=torch.float32, device=predictor.device)
        output, scores, logits = predictor.predict_torch(
            None, None, boxes=prompts, multimask_output=False, return_logits=False
        )
        if output.shape != (len(boxes), 1, *FRAME_SHAPE) or output.dtype != torch.bool:
            raise ValueError("Unexpected MobileSAM output shape or data type.")
        if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
            raise ValueError("Non-finite MobileSAM output.")
        for i, mask in zip(boxes, output[:, 0].cpu().numpy()):
            masks[f"r{i:02d}"] = mask
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="GraspNet root containing scenes/")
    parser.add_argument("--checkpoint", type=Path, required=True, help="MobileSAM ViT-T checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Destination for group folders")
    parser.add_argument("--views", type=Path, default=Path(__file__).with_name("views.csv"))
    parser.add_argument("--split", choices=["holdout", "dev"], default="holdout")
    parser.add_argument("--group", choices=["A", "B"], help="Default: both available groups")
    parser.add_argument("--scene", help="Optional single scene, e.g. scene_0035")
    args = parser.parse_args()

    with args.views.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["split"] == args.split
            and (args.group is None or row["group"] == args.group)
            and (args.scene is None or row["scene"] == args.scene)
        ]
    if not rows:
        parser.error("No views match the requested split, group and scene.")
    predictor = load_predictor(args.checkpoint)
    for i, row in enumerate(rows, 1):
        folder = args.output / row["group"]
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{row['scene']}_{row['frame']}.npz"
        masks = predict_frame(predictor, args.root, row)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **masks)
        print(f"[{i}/{len(rows)}] {path}", flush=True)


if __name__ == "__main__":
    main()
