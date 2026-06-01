# SLAM 2026 Final: Mip-Splatting Reproduction and Improvements

This branch reproduces and modifies the official Mip-Splatting codebase for the SLAM final project. All reported numbers were run on an NVIDIA GeForce RTX 4070 Laptop GPU with CUDA 12.4 on Windows.

GitHub branch: https://github.com/ouyangyitong1-cmyk/mip-splatting/tree/improvement

## Improvements

1. **Edge-aware reconstruction loss** (`utils/edge_loss.py`, `train.py`)
   - Adds a Sobel-gradient weighted L1 term after a warmup period.
   - Flags: `--edge_loss_weight`, `--edge_loss_warmup`, `--edge_loss_percentile`.
   - Hypothesis: emphasizing high-gradient pixels should improve thin structures and texture boundaries.

2. **Adaptive 3D filter recomputation** (`train.py`)
   - Replaces the fixed post-densification 100-iteration recomputation with a convergence-aware gate.
   - Flags: `--adaptive_filter_update`, `--filter_delta_threshold`, `--filter_max_skip`.
   - Densification/pruning still forces a filter refresh; only late-stage periodic refreshes may be skipped.

Default values preserve baseline behavior unless the new flags are explicitly enabled.

## Environment

Official PyTorch 1.12/CUDA 11.x setup failed on this RTX 4070 Laptop/Windows environment because the conda environment pulled incompatible recent runtime DLLs. The submitted experiments therefore use a documented Windows-compatible CUDA 12.4 environment:

```powershell
conda env create -f environment_windows.yml
conda activate mip_splatting_win
```

Build the CUDA extensions from a VS 2022 Build Tools shell:

```cmd
call C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat
set "PYTHONNOUSERSITE=1"
set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "TORCH_CUDA_ARCH_LIST=8.9"
python -m pip install --no-build-isolation submodules\diff-gaussian-rasterization submodules\simple-knn
```

On Windows, the two submodule `setup.py` files disable the ninja backend to avoid a path-resolution failure in this local MSVC/CUDA setup.

## Data

The two final scenes are `lego` and `ficus` from NeRF Synthetic. The data were downloaded from the Hugging Face mirror `pablovela5620/nerf-synthetic-mirror` and converted with:

```powershell
python convert_blender_data.py --blender_dir C:\Users\13840\Documents\Codex\SLAM2026Final\data\nerf_synthetic_raw --object_name lego --out_dir multi-scale
python convert_blender_data.py --blender_dir C:\Users\13840\Documents\Codex\SLAM2026Final\data\nerf_synthetic_raw --object_name ficus --out_dir multi-scale
```

## Commands

Run one baseline scene:

```powershell
python scripts\run_slam_final_experiments.py --dataset_dir multi-scale --output_dir outputs/slam_final --log_dir logs/slam_final --scenes lego --variants baseline --iterations 30000
```

Run the full matrix:

```powershell
python scripts\run_slam_final_experiments.py --dataset_dir multi-scale --output_dir outputs/slam_final --log_dir logs/slam_final --scenes lego ficus --variants baseline edge adaptive_filter combined --iterations 30000
```

Variant flags:

- `baseline`: no new flags.
- `edge`: `--edge_loss_weight 0.5 --edge_loss_warmup 500 --edge_loss_percentile 0.9`.
- `adaptive_filter`: `--adaptive_filter_update --filter_delta_threshold 0.01 --filter_max_skip 500`.
- `combined`: edge + adaptive filter flags.

Aggregate metrics and make figures:

```powershell
python scripts\aggregate_slam_final_metrics.py --output_dir outputs/slam_final --scenes lego ficus --variants baseline edge adaptive_filter combined --csv_path results/slam_final_metrics.csv --json_path results/slam_final_metrics.json
python scripts\make_slam_final_figures.py --output_dir outputs/slam_final --figure_dir results/figures
```

## Logs and Results

- Training/render/metric logs: `logs/slam_final/`
- Raw metrics: `results/slam_final_metrics.csv`, `results/slam_final_metrics.json`
- Per-scene raw metrics: `outputs/slam_final/*/*/results.json`
- Runtime statistics: `outputs/slam_final/*/*/train_stats.json` and `test_render_stats.json`
- Visual comparisons: `results/figures/`

The edge-aware loss did not improve final metrics on the selected scenes. The adaptive filter preserved quality and reduced recomputations on `ficus`, but gave little speedup on `lego`. These negative and mixed results are reported honestly in the final PDF.
