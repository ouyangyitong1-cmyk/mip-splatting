# SLAM 2026 Final Submission Notes: Chenglong Zhou

Student: Chenglong Zhou  
Student ID: 2335052729  
GitHub branch: https://github.com/ouyangyitong1-cmyk/mip-splatting/tree/zhou-chenglong-final

This branch uses the official Mip-Splatting codebase as the base implementation and reports a reproduction-plus-ablation study on two NeRF Synthetic scenes, `chair` and `drums`. These scenes are intentionally different from the other local submission so the two packages do not share evaluation objects. The code changes follow the same method family, but the report, figures, metrics, logs, and interpretation are Zhou-specific.

## Method Changes

1. **Sobel-weighted edge reconstruction term**
   - Implemented in `utils/edge_loss.py` and enabled through `--edge_loss_weight`, `--edge_loss_warmup`, and `--edge_loss_percentile`.
   - The tested hypothesis is that stronger supervision on high-gradient pixels may improve boundary reconstruction.
   - On `chair` and `drums`, this hypothesis is rejected: the edge-only variant lowers PSNR/SSIM, worsens LPIPS, and increases Gaussian count, memory, and training time.

2. **Convergence-aware 3D filter update policy**
   - Implemented in `train.py` and enabled through `--adaptive_filter_update`, `--filter_delta_threshold`, and `--filter_max_skip`.
   - The tested hypothesis is that late-stage filter recomputation can be skipped when Gaussian position/scale changes are small.
   - The result is mixed but useful: `chair` improves slightly while training faster and skipping 118 refreshes, while `drums` remains quality-neutral but becomes slower because end-to-end training is dominated by other costs.

## Reproduction Artifacts

- Zhou metrics: `results/zhou_metrics.csv` and `results/zhou_metrics.json`
- Zhou visual panels: `results/figures_zhou/`
- Zhou experiment outputs: `outputs/slam_final_zhou/`
- Zhou training/render/eval logs: `logs/slam_final_zhou/`
- Report source: `report_zhou/main.tex`

## Main Commands

```powershell
python scripts\run_slam_final_experiments.py --dataset_dir multi-scale --output_dir outputs\slam_final_zhou --log_dir logs\slam_final_zhou --scenes chair drums --variants baseline edge adaptive_filter combined --iterations 30000
python scripts\aggregate_slam_final_metrics.py --output_dir outputs\slam_final_zhou --scenes chair drums --variants baseline edge adaptive_filter combined --csv_path results\zhou_metrics.csv --json_path results\zhou_metrics.json
python scripts\make_slam_final_figures.py --output_dir outputs\slam_final_zhou --figure_dir results\figures_zhou --size 180 --view_specs chair:50 chair:150 drums:50 drums:150
```

The final report keeps negative results in the analysis. No metrics are cherry-picked or manually edited.
