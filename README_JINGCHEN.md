# SLAM 2026 Final: Mip-Splatting Reproduction and Stress Test

Student: Jingchen Zhang
Student ID: 2335052625
Branch: https://github.com/ouyangyitong1-cmyk/mip-splatting/tree/zhang-jingchen-final

This branch contains an independent SLAM final-project submission based on the official Mip-Splatting repository. The selected NeRF Synthetic objects are `mic` and `ship`; they are intentionally different from the other local submissions.

## Method Variants

The code evaluates four variants:

- `baseline`: original Mip-Splatting behavior.
- `edge`: baseline plus Sobel-gradient weighted reconstruction loss.
- `adaptive_filter`: baseline plus stability-gated 3D filter recomputation.
- `combined`: both proposed changes.

The new flags are optional. When the edge and adaptive flags are disabled, the training loop follows the baseline path.

## Reproduction Note

The `mic` scene was trained with the standard 30,000-iteration setting. The first full `ship` attempt with the default densification horizon failed with a CUDA out-of-memory error at iteration 12010. That failed log is preserved as:

```text
logs/slam_final_jingchen/baseline/ship_train_official_oom.log
```

To finish a truthful same-object comparison on this GPU, every final `ship` variant uses 30,000 iterations with `--densify_until_iter 8000`. This is a memory-safe protocol deviation, and the report discusses it explicitly.

## Final Commands

```powershell
python scripts\run_slam_final_experiments.py `
  --dataset_dir multi-scale `
  --output_dir outputs\slam_final_jingchen `
  --log_dir logs\slam_final_jingchen `
  --scenes mic ship `
  --variants baseline edge adaptive_filter combined `
  --iterations 30000 `
  --skip_completed `
  --memory_safe_scenes ship `
  --memory_safe_densify_until_iter 8000
```

Metric aggregation and figures:

```powershell
python scripts\aggregate_slam_final_metrics.py `
  --output_dir outputs\slam_final_jingchen `
  --scenes mic ship `
  --variants baseline edge adaptive_filter combined `
  --csv_path results\jingchen_metrics.csv `
  --json_path results\jingchen_metrics.json

python scripts\make_slam_final_figures.py `
  --output_dir outputs\slam_final_jingchen `
  --figure_dir results\figures_jingchen `
  --size 180 `
  --view_specs mic:50 mic:150 ship:50 ship:150
```

## Results Summary

| Scene | Variant | PSNR | SSIM | LPIPS | Train min | Peak VRAM MB | FPS | Gaussians | Filter skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mic | baseline | 31.729 | 0.9862 | 0.0150 | 17.41 | 3660 | 20.52 | 414154 | 0 |
| mic | edge | 31.631 | 0.9858 | 0.0158 | 101.24 | 3947 | 21.48 | 583884 | 0 |
| mic | adaptive_filter | 31.739 | 0.9863 | 0.0149 | 17.30 | 3649 | 20.85 | 407422 | 119 |
| mic | combined | 31.571 | 0.9856 | 0.0158 | 77.09 | 3934 | 21.85 | 578750 | 119 |
| ship | baseline | 29.910 | 0.9220 | 0.0672 | 120.97 | 3572 | 8.95 | 353936 | 0 |
| ship | edge | 29.768 | 0.9198 | 0.0689 | 202.42 | 3722 | 10.82 | 432339 | 0 |
| ship | adaptive_filter | 29.921 | 0.9218 | 0.0673 | 116.56 | 3573 | 11.46 | 353865 | 121 |
| ship | combined | 29.708 | 0.9194 | 0.0691 | 157.91 | 3721 | 11.16 | 431591 | 124 |

Main finding: the edge-aware loss is a negative result on both selected objects, while adaptive 3D filter recomputation preserves quality and reduces filter refreshes from 292 to about 171-173. The runtime win is modest but measurable on `ship`.

## Artifacts

- Report source: `report_jingchen/main.tex`
- Final metrics: `results/jingchen_metrics.csv`, `results/jingchen_metrics.json`
- Visual comparisons: `results/figures_jingchen/`
- Training/render/metric logs: `logs/slam_final_jingchen/`
- Per-run outputs and configs: `outputs/slam_final_jingchen/`
