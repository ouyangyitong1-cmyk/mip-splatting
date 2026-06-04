# Boyang Zhang SLAM Final Project

Student: Boyang Zhang  
Student ID: 2335051429  
Branch: <https://github.com/ouyangyitong1-cmyk/mip-splatting/tree/zhang-boyang-final>

This branch reuses the official Mip-Splatting codebase and evaluates two optional changes on Mip-NeRF 360 real scenes: `bonsai` and `counter`. These scenes were selected to keep this package distinct from prior scene choices.

## Method Changes

1. Edge-aware reconstruction loss
   - File: `utils/edge_loss.py`
   - Flags: `--edge_loss_weight`, `--edge_loss_warmup`, `--edge_loss_percentile`
   - Final setting: `--edge_loss_weight 0.5 --edge_loss_warmup 500 --edge_loss_percentile 0.9`

2. Adaptive 3D filter update
   - File: `train.py`
   - Flags: `--adaptive_filter_update`, `--filter_delta_threshold`, `--filter_max_skip`
   - Final setting: `--adaptive_filter_update --filter_delta_threshold 0.01 --filter_max_skip 500`

Defaults preserve baseline behavior when no new flags are passed.

## Data

Official Mip-NeRF 360 data was downloaded from:

```powershell
curl.exe -L -C - --retry 999 --retry-all-errors --retry-delay 10 -o C:\Users\13840\Documents\Codex\SLAM2026Final\data\mipnerf360_raw\360_v2.zip https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
```

Only `bonsai` and `counter` were extracted into:

```text
360_v2/bonsai
360_v2/counter
```

Scene checks:

```text
bonsai: 292 images, sparse/0 cameras.bin images.bin points3D.bin
counter: 240 images, sparse/0 cameras.bin images.bin points3D.bin
```

## Protocol

The official 30k run was not practical on the laptop deadline path, so the final matrix uses a consistent resource-safe protocol for every scene and variant:

```text
iterations: 2000
densify_until_iter: 1000
resolution: -r 2
kernel_size: 0.1
data_device: cpu
render_data_device: cpu
seed: 0 fixed by train.py
```

This protocol is not claimed as an official leaderboard result. It is a fair within-project ablation because all variants share the same scene split, iteration count, and device setup.

## Commands

Full matrix:

```powershell
C:\Users\13840\miniconda3\envs\mip_splatting_win\python.exe scripts\run_slam_final_experiments.py `
  --dataset_dir 360_v2 `
  --output_dir outputs\slam_final_boyang `
  --log_dir logs\slam_final_boyang `
  --scenes bonsai counter `
  --variants baseline edge adaptive_filter combined `
  --iterations 2000 `
  --resolution 2 `
  --data_device cpu `
  --render_data_device cpu `
  --densify_until_iter 1000 `
  --skip_completed `
  --continue_on_error
```

Aggregate and figures:

```powershell
C:\Users\13840\miniconda3\envs\mip_splatting_win\python.exe scripts\aggregate_slam_final_metrics.py `
  --output_dir outputs\slam_final_boyang `
  --scenes bonsai counter `
  --variants baseline edge adaptive_filter combined `
  --csv_path results\boyang_metrics.csv `
  --json_path results\boyang_metrics.json

C:\Users\13840\miniconda3\envs\mip_splatting_win\python.exe scripts\make_slam_final_figures.py `
  --output_dir outputs\slam_final_boyang `
  --figure_dir results\figures_boyang `
  --iteration 2000 `
  --resolution 2 `
  --views bonsai:0 bonsai:20 counter:0 counter:20
```

## Results

| Scene | Variant | PSNR | SSIM | LPIPS | Train min | VRAM MB | FPS | Gaussians | Updates | Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bonsai | baseline | 27.549 | 0.8936 | 0.2582 | 5.73 | 1033 | 0.682 | 355073 | 12 | 0 |
| bonsai | edge | 27.658 | 0.8935 | 0.2582 | 6.08 | 1059 | 0.694 | 373622 | 12 | 0 |
| bonsai | adaptive_filter | 27.583 | 0.8940 | 0.2573 | 5.64 | 1029 | 0.689 | 354510 | 12 | 0 |
| bonsai | combined | 27.639 | 0.8933 | 0.2578 | 5.71 | 1060 | 0.674 | 373683 | 12 | 0 |
| counter | baseline | 25.218 | 0.8328 | 0.3009 | 5.42 | 856 | 0.628 | 233257 | 12 | 0 |
| counter | edge | 25.273 | 0.8318 | 0.3020 | 5.45 | 873 | 0.628 | 243249 | 12 | 0 |
| counter | adaptive_filter | 25.219 | 0.8324 | 0.3010 | 5.17 | 852 | 0.624 | 232659 | 12 | 0 |
| counter | combined | 25.290 | 0.8316 | 0.3016 | 5.54 | 872 | 0.621 | 243813 | 12 | 0 |

## Interpretation

- Edge loss slightly improves PSNR on both scenes, but it increases Gaussian count and has mixed LPIPS behavior.
- Adaptive filter update preserves quality, but the chosen gate never skips in this reduced 360 protocol. This is a truthful negative result for the efficiency goal.
- The combined variant follows the edge-loss behavior because the adaptive gate is inactive under this threshold.

## Artifacts

- Raw metrics: `results/boyang_metrics.csv`, `results/boyang_metrics.json`
- Figures: `results/figures_boyang`
- Logs: `logs/slam_final_boyang`
- Final report source: `report_boyang/main.tex`
- Final PDF: `2335051429_张博洋_SLAM2026Final.pdf`
