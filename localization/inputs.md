# RealSense views and instance prompts

Download the training scenes from [GraspNet-1Billion](https://graspnet.net/datasets.html).
The study uses the RealSense recordings for `scene_0000` through `scene_0099`.
The split in [views.csv](views.csv) belongs to this retrospective analysis.
It is separate from the official GraspNet test split.

| Split | Group | Frame IDs in each scene | Scenes | Placements | Visible boxes |
| --- | --- | --- | ---: | ---: | ---: |
| dev | A | 0000, 0064, 0128, 0192 | 20 | 189 | 751 |
| holdout | A | 0000, 0064, 0128, 0192 | 80 | 768 | 3,042 |
| holdout | B | 0032, 0096, 0160, 0224 | 80 | 768 | 3,027 |

Each row identifies one camera frame. Keep leading zeros in frame and asset IDs.
Groups A and B observe the same 768 evaluation placements from disjoint views.
Pair estimates by `(scene, asset)` and resample by physical scene.

## Prompts and identities

Under `scenes/<scene>/realsense/`, use the aligned `rgb/<frame>.png`,
`label/<frame>.png` and `depth/<frame>.png` at 1280 by 720 pixels.
The pipe-separated `assets` field preserves the order of `cls_indexes` in
`meta/<frame>.mat`, with one subtracted from each entry. Each asset occurs once
per scene. The annotations supply the correspondence across views.

For each asset, take the tight inclusive XYXY box over every pixel with label
`int(asset) + 1`. When no such pixel exists, keep the track and omit that prompt.
The study used [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) ViT-T
with RGB input and one batch of transformed boxes per frame. Set
`multimask_output=False` and retain the full-resolution Boolean masks, including
overlaps. The checkpoint used for both groups had SHA-256
`6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`.

## Geometry and evaluation

Use `camK.npy` for intrinsics. Positive depth samples are in millimetres
(`factor_depth = 1000`). The camera-to-table transform is
`cam0_wrt_table.npy @ camera_poses.npy[int(frame)]`. Convert its translation
from metres to millimetres before applying it to points in millimetres.
For evaluation, transform the annotated model origins from the MAT poses
to the table frame and average them over the four frames of each group
separately. The estimator uses no object poses or meshes.
