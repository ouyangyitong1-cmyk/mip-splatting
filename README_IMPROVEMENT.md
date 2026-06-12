# SLAM 2026 Final Improvement: Chenglong Zhou

Student: Chenglong Zhou  
Student ID: 2335052729  
Branch: `zhou-chenglong-final-v2`

This branch reproduces and extends Mip-Splatting on two NeRF Synthetic scenes, `chair` and `drums`. The project keeps the original Mip-Splatting baseline as a control and evaluates two method-level changes: Sobel-weighted edge supervision and convergence-aware 3D filter maintenance. The v2 revision adds three random seeds, edge-weight sensitivity, adaptive-threshold sensitivity, and profile measurements for filter maintenance.

## Method Changes

1. **Sobel-weighted edge reconstruction loss**
   - Implemented in `utils/edge_loss.py` and integrated in `train.py`.
   - Enabled by `--edge_loss_weight`, `--edge_loss_warmup`, and `--edge_loss_percentile`.
   - Tested weights: `0.1`, `0.25`, and `0.5`.
   - Hypothesis: stronger supervision on high-gradient pixels should reduce boundary residuals.

2. **Adaptive 3D filter maintenance**
   - Implemented in `train.py`.
   - Enabled by `--adaptive_filter_update`, `--filter_delta_threshold`, and `--filter_max_skip`.
   - Tested thresholds: `0.005`, `0.01`, and `0.02`.
   - Hypothesis: late-stage 3D filter refreshes can be skipped when Gaussian position/scale changes are small.

3. **Reproducibility and profiling**
   - `train.py` records seed, filter refresh calls, refresh/skip counts, refresh time, adaptive-check time, Gaussian count, VRAM, and total training time in `train_stats.json`.
   - `scripts/run_slam_final_extended.py` writes one auditable command log per seed/variant/scene plus `logs/slam_final_zhou_extended/driver.stdout.log`.
   - `scripts/aggregate_slam_final_extended.py` aggregates raw per-run metrics and mean/std summaries from JSON artifacts.

## Experiment Matrix

Scenes:

```text
chair drums
```

Seeds:

```text
0 42 123
```

Primary variants:

```text
baseline edge_w0p5 adaptive_t0p01 combined_w0p5_t0p01
```

Sensitivity variants:

```text
edge_w0p1 edge_w0p25 edge_w0p5
adaptive_t0p005 adaptive_t0p01 adaptive_t0p02
```

All runs use 30000 iterations, white background, kernel size 0.1, and the same converted multi-scale NeRF Synthetic data.

## One-Line Commands

Run the full v2 matrix:

```powershell
conda activate mip_splatting_win
python scripts\run_slam_final_extended.py --dataset_dir <converted_multi_scale_root> --output_dir outputs\slam_final_zhou_extended --log_dir logs\slam_final_zhou_extended --scenes chair drums --seeds 0 42 123 --iterations 30000 --retries 1
```

Write or repair the manifest without launching training:

```powershell
python scripts\run_slam_final_extended.py --dataset_dir <converted_multi_scale_root> --output_dir outputs\slam_final_zhou_extended --log_dir logs\slam_final_zhou_extended --scenes chair drums --seeds 0 42 123 --iterations 30000 --retries 1 --manifest_only
```

Aggregate raw and summary metrics:

```powershell
python scripts\aggregate_slam_final_extended.py --output_dir outputs\slam_final_zhou_extended --result_dir results\zhou_extended --scenes chair drums --seeds 0 42 123
```

Generate report figures:

```powershell
python scripts\make_slam_final_extended_figures.py --output_dir outputs\slam_final_zhou_extended --summary_csv results\zhou_extended\zhou_extended_summary.csv --figure_dir results\figures_zhou_v2 --seed 0 --iteration 30000 --size 320 --view_specs chair:50 chair:150 drums:50 drums:150
```

Generate, package, and validate the final submission:

```powershell
python scripts\finalize_zhou_v2_submission.py --project_root .
```

The finalizer runs aggregation, figure generation, report writing, PDF compilation, GitHub link generation, evidence packaging, ZIP creation, and acceptance validation. The equivalent manual commands are:

```powershell
python scripts\write_zhou_v2_report.py --summary_csv results\zhou_extended\zhou_extended_summary.csv --out report_zhou\main.tex
python scripts\package_zhou_v2.py --package_dir submission_data_zhou_v2 --report_pdf 2335052729_周成龙_SLAM2026Final.pdf --github_link GitHub_Link_Zhou.txt --zip_path 2335052729_周成龙_SLAM2026Final.zip
python scripts\validate_zhou_v2_submission.py --project_root . --package_dir submission_data_zhou_v2 --zip_path 2335052729_周成龙_SLAM2026Final.zip --pdf_path 2335052729_周成龙_SLAM2026Final.pdf --github_link GitHub_Link_Zhou.txt
```

The validator checks matrix completeness, raw CSV traceability, report page count, AI usage disclosure, old-scene leakage, package contents, and the strict final ZIP filename.

## Environment

The submitted experiments are run on Windows with:

```text
Python 3.10
PyTorch 2.6.0+cu124
CUDA Toolkit 12.4
NVIDIA GeForce RTX 4070 Laptop GPU
```

Use `PYTHONNOUSERSITE=1` when running the scripts so user-site packages do not override the conda environment.

## Artifact Locations

- Extended models: `outputs/slam_final_zhou_extended/seed_<seed>/<variant>/<scene>/`
- Logs: `logs/slam_final_zhou_extended/seed_<seed>/<variant>/`
- Raw metrics: `results/zhou_extended/zhou_extended_raw.csv`
- Mean/std summary: `results/zhou_extended/zhou_extended_summary.csv`
- Primary report table: `results/zhou_extended/zhou_primary_summary.csv`
- Edge-weight ablation: `results/zhou_extended/zhou_edge_weight_ablation.csv`
- Adaptive-threshold ablation: `results/zhou_extended/zhou_adaptive_threshold_ablation.csv`
- Figures: `results/figures_zhou_v2/`
- Evidence package: `submission_data_zhou_v2/`
- Final ZIP: `2335052729_周成龙_SLAM2026Final.zip`

The final report keeps negative and mixed results visible. Metrics are generated from per-run JSON files rather than copied from another report or manually invented.
