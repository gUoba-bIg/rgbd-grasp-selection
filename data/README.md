# Supplementary Data 1

Derived measurements for *Visibility-Guided RGB-D Point Selection for 3D Object Localization and Six-DoF Grasp Analysis*.

[Download Supplementary Data 1](https://raw.githubusercontent.com/gUoba-bIg/rgbd-grasp-selection/ivc-data-v1/data/Supplementary_Data_1.zip) · [View the analysis code](https://github.com/gUoba-bIg/rgbd-grasp-selection/tree/ivc-localization-v1/localization)

The ZIP contains a data dictionary and 15 CSV files. The two experiments use separate scene identifiers.

| Files | Contents | Sampling unit |
| --- | --- | --- |
| `views.csv` | Scene, frame and object index for both view sets and the development split | RealSense frame |
| `paired/` | Group A positions, errors, mask comparisons and paired summaries | Object placement within scene |
| `paired/repeat/` | Group B estimates and comparisons for the same 768 placements | The same 80 physical scenes |
| `simulation/` | Per-scene measurements and contrasts for fixed-bank rescoring in supplementary Table S26a | Simulated scene, stratified by object and position |

To check the real-scene results from the repository root, use Python with NumPy.

```sh
python localization/reproduce_metrics.py data/Supplementary_Data_1.zip
```

See [inputs and calibration](../localization/inputs.md) for the [GraspNet-1Billion](https://graspnet.net/datasets.html) recordings. The archive excludes raw images, checkpoints and manuscript files.

**Version** `ivc-data-v1`

**SHA-256** `a6aad56845db6a898ef27dad905c3332394c9715b3102135911cdf864c7ba724`
