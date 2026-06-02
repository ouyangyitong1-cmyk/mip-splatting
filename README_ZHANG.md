# SLAM 2026 Final Submission Notes: Zeyuan Zhang

Student: Zeyuan Zhang  
Student ID: 2335052627  
GitHub branch: https://github.com/ouyangyitong1-cmyk/mip-splatting/tree/zhang-zeyuan-final

This branch uses the official Mip-Splatting implementation as the base code and reports a reproduction-plus-ablation study on two NeRF Synthetic scenes, `hotdog` and `materials`. These scenes are intentionally different from the other local submissions, so the final package does not share evaluation objects with them.

## Method Changes

1. **Sobel-weighted edge reconstruction**
   - Implemented in `utils/edge_loss.py` and enabled by `--edge_loss_weight`, `--edge_loss_warmup`, and `--edge_loss_percentile`.
   - The tested setting is `edge_loss_weight=0.5`, warmup after 500 iterations, and 0.9 gradient percentile normalization.
   - On `hotdog` and `materials`, this hypothesis is rejected: edge-only lowers PSNR, worsens LPIPS, and increases training time, memory, and Gaussian count.

2. **Adaptive 3D filter update policy**
   - Implemented in `train.py` and enabled by `--adaptive_filter_update`, `--filter_delta_threshold`, and `--filter_max_skip`.
   - The tested setting is threshold 0.01 and maximum skip interval 500.
   - The result is scene dependent: `hotdog` skips 74 filter refreshes, trains 0.35 minutes faster, and slightly improves PSNR/LPIPS; `materials` remains quality-neutral but does not skip refreshes under the same conservative gate.

## Reproduction Artifacts

- Zhang metrics: `results/zhang_metrics.csv` and `results/zhang_metrics.json`
- Zhang visual panels: `results/figures_zhang/`
- Zhang experiment outputs: `outputs/slam_final_zhang/`
- Zhang training/render/eval logs: `logs/slam_final_zhang/`
- Report source: `report_zhang/main.tex`

## Main Commands

```powershell
python convert_blender_data.py --blender_dir C:\Users\13840\Documents\Codex\SLAM2026Final\data\nerf_synthetic_raw --object_name hotdog --out_dir multi-scale
python convert_blender_data.py --blender_dir C:\Users\13840\Documents\Codex\SLAM2026Final\data\nerf_synthetic_raw --object_name materials --out_dir multi-scale

python scripts\run_slam_final_experiments.py --dataset_dir multi-scale --output_dir outputs\slam_final_zhang --log_dir logs\slam_final_zhang --scenes hotdog materials --variants baseline edge adaptive_filter combined --iterations 30000
python scripts\aggregate_slam_final_metrics.py --output_dir outputs\slam_final_zhang --scenes hotdog materials --variants baseline edge adaptive_filter combined --csv_path results\zhang_metrics.csv --json_path results\zhang_metrics.json
python scripts\make_slam_final_figures.py --output_dir outputs\slam_final_zhang --figure_dir results\figures_zhang --size 180 --view_specs hotdog:50 hotdog:150 materials:50 materials:150
```

## Main Results

- Baseline reproduction: `hotdog` reaches 36.140 dB PSNR; `materials` reaches 30.097 dB PSNR.
- Edge-only: PSNR drops by 0.099 dB on `hotdog` and 0.136 dB on `materials`.
- Adaptive filter: `hotdog` improves by 0.021 dB and skips 74 refreshes; `materials` changes by -0.008 dB and skips none.
- Combined: dominated by the edge-loss failure, with both scenes below baseline.

The final report keeps negative and mixed results in the analysis. No metrics are cherry-picked or manually edited.
