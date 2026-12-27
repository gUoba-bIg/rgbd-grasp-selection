# Visibility-guided RGB-D point selection

These scripts estimate the XYZ position of an object's model origin in the table frame, in millimetres. Each estimate uses four views. A second group of four views measures how much the estimate changes for the same physical placement. The [input guide](inputs.md) describes the annotations, camera convention and [view index](views.csv).

## Check the published statistics

Run the commands below from this directory. With Python and NumPy, the manuscript's Supplementary Data 1 is sufficient for the first check.

```sh
python reproduce_metrics.py /path/to/Supplementary_Data_1.zip
```

This command reconstructs Table 3, checks the archived method summaries and computes paired contrasts and sampled mask IoU. It reads the three error components for group A and the archived Euclidean distances for group B. It computes A–B distances from the paired XYZ coordinates. To calculate both groups' errors directly from the annotations, use the reference step below.

## Run from the RealSense recordings

Use Python 3.12 in a separate environment. The geometry and evaluation scripts run on the CPU. The optional distribution plot requires Matplotlib.

```sh
python -m pip install -r requirements.txt
```

For mask inference, install the [MobileSAM source used in the study](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2) and make the `mobile_sam` package importable. Obtain the ViT-T checkpoint from the same project. The inference environment used PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 12.6, timm 0.9.2 and Pillow 11.3.0. The script verifies the checkpoint digest before loading it. The original recordings, checkpoint and third-party packages are external inputs.

Replace `/data/graspnet` with the directory containing `scenes/`. Choose a fresh output directory for each run. To check one scene first, append `--scene scene_0035` to each of the first three commands and use separate output paths for the subsequent full run.

```sh
python prepare_masks.py --root /data/graspnet --checkpoint /models/mobile_sam.pt --output new_outputs/masks
python localize.py --root /data/graspnet --masks new_outputs/masks --output new_outputs/positions.csv
python localize.py --root /data/graspnet --reference --output new_outputs/reference.csv
python evaluate_positions.py --positions new_outputs/positions.csv --reference new_outputs/reference.csv
```

The first command creates one NPZ file per frame under `A/` or `B/`. The Boolean arrays `r00`, `r01`, … follow the asset order in the view index. The second command reads masks, depth and camera calibration. Only the third command reads object poses, averaging registered model origins separately for each group. The fourth command evaluates paired estimates without the supplementary ZIP. It reports incomplete pairs as errors so the denominator cannot silently change.

For a distribution plot, install Matplotlib and add `--plot new_outputs/distributions.png` to the evaluation command. The horizontal scale is linear up to 5 mm and logarithmic above 5 mm.

To compare the full replay with the archived coordinates and point counts, run

```sh
python reproduce_metrics.py /path/to/Supplementary_Data_1.zip --positions new_outputs/positions.csv --reference new_outputs/reference.csv
```

This checks 12 methods in A and 14 in B. The two additional B controls are statistical outlier removal and a symmetric depth test. Numerical variation across inference environments may affect masks and coordinates. The archive comparison uses an absolute tolerance of 1e-8 for numerical fields.

## Reading the estimates

The native-resolution mask stays fixed. For each view with at least 100 valid in-mask measurements, the estimator samples even rows and columns. It projects the samples back into all four views. At overlaps the mask with the largest interior distance owns the pixel, with ties resolved by track order.

A view votes only when its valid measured depth agrees with the projection within 6 mm. Tied ownership votes use the source view. A depth measurement more than 6 mm behind the projected point contradicts that point. A closer occluding surface more than 6 mm away casts no vote or veto. At a matching surface, a projection more than two pixels outside the target mask also fails the visibility check.

If fewer than 32 samples survive, the readout uses the original samples. It fits the horizontal center to the midpoints of trimmed extents in 12 directions and sets Z to half the 98th percentile of table-relative elevation. This estimates translation only.

| Method | Point selection | Mean A error (mm) | Mean B error (mm) | Mean A–B distance (mm) |
| --- | --- | ---: | ---: | ---: |
| `pool_trim` | Pooling with 2% lateral trim | 13.51 | 12.72 | 6.60 |
| `two_hits` | Two depth-consistent mask views | 11.90 | 10.86 | 4.39 |
| `vote` | Ownership votes | 12.42 | 11.97 | 6.67 |
| `visibility` | Signed visibility | 11.21 | 10.23 | 5.38 |
| `single_owner` | Source ownership and visibility | 10.83 | 9.86 | 5.04 |
| `full` | Ownership votes and visibility | 10.88 | 9.87 | 5.11 |

The comparison with trimmed pooling includes a change in lateral trim. The `pool` arm uses the same 1% trim as `full`. The source-only ownership control gives similar errors to the full rule. Viewpoint agreement and localization accuracy measure different properties.

The 95% intervals use 20,000 paired resamples of physical scenes with seed 251512. Each placement carries equal weight within a resample. A and B share 768 placements in 80 previously recorded scenes. These data do not measure robot execution success.
