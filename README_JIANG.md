# Jiang Huxiang SLAM Final Self-Run Results

Student: Jiang Huxiang  
Student ID: 2335053213

This branch records the self-run Mip-Splatting experiment evidence for two Mip-NeRF 360 outdoor scenes, `bicycle` and `flowers`.

Protocol:

- scenes: `bicycle`, `flowers`
- variants: `baseline`, `edge`, `adaptive_filter`, `combined`
- iterations: `5000`
- resolution factor: `2`
- data/render device: `cpu`
- densify_until_iter: `1000`
- output root: `outputs/slam_final_jiang_selfrun`

The aggregate metrics are in `results/jiang_selfrun_metrics.csv` and `results/jiang_selfrun_metrics.json`. Fixed-view comparison panels are in `results/figures_jiang_selfrun`.

Resource note: an initial 5,000-iteration outdoor run with densification until 2,500 ran out of CUDA memory on `bicycle`, so the final matrix keeps 5,000 iterations and uses a conservative densification cutoff of 1,000.
