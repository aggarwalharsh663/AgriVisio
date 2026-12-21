# Track B: Real-Photo Validation Report

**Generated**: 2026-12-21T15:52:07.296839+00:00
**Ground Truth Status**: UNVERIFIED (no human ground-truth labels provided yet)
**Calibration Status**: Uncalibrated (measurements reported in pixels `px`; assumed 0.12 mm/px fallback not treated as physical ground truth).

## Real-Photo Diagnostic Summary
| Image | Detected Grains | Good | Broken | Chalky | Discolored | Mean Conf | Low Conf | Median Length (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sample_1.jpg` | 498 | 323 | 162 | 12 | 1 | 0.9572 | 5 | 38.6 px |
| `sample_2.jpg` | 262 | 167 | 78 | 0 | 17 | 0.9634 | 4 | 53.3 px |

## Honest Accuracy Statement
- All classification accuracy metrics (`0.9991`) in `training/reports/` come from **synthetic simulator scenes**.
- **Real-world accuracy is NOT claimed** until `validation/real_ground_truth.csv` is populated with human-verified labels and physical calibration targets.
- Annotation template generated at: `validation\real_ground_truth_template.csv`
