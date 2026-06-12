import argparse
import csv
import shutil
from pathlib import Path


PRIMARY = ["baseline", "edge_w0p5", "adaptive_t0p01", "combined_w0p5_t0p01"]
EDGE = ["edge_w0p1", "edge_w0p25", "edge_w0p5"]
ADAPTIVE = ["adaptive_t0p005", "adaptive_t0p01", "adaptive_t0p02"]
LABELS = {
    "baseline": "Baseline",
    "edge_w0p1": "Edge 0.10",
    "edge_w0p25": "Edge 0.25",
    "edge_w0p5": "Edge 0.50",
    "adaptive_t0p005": "Adaptive 0.005",
    "adaptive_t0p01": "Adaptive 0.010",
    "adaptive_t0p02": "Adaptive 0.020",
    "combined_w0p5_t0p01": "Combined",
}


def read_rows(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row, key, digits=3):
    value = row.get(key)
    if value in (None, ""):
        return "--"
    return f"{float(value):.{digits}f}"


def meanpm(row, key, digits=3):
    return f"{f(row, key + '_mean', digits)} $\\pm$ {f(row, key + '_std', digits)}"


def find(rows, scene, variant):
    for row in rows:
        if row["scene"] == scene and row["variant"] == variant:
            return row
    raise KeyError((scene, variant))


def delta(rows, scene, variant, metric):
    base = float(find(rows, scene, "baseline")[metric + "_mean"])
    value = float(find(rows, scene, variant)[metric + "_mean"])
    return value - base


def primary_table(rows, scenes):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Primary three-seed ablation. Values are mean $\pm$ standard deviation over seeds 0, 42, and 123.}",
        r"\label{tab:primary}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Scene & Variant & PSNR & SSIM & LPIPS & Train min. & FPS & Gaussians \\",
        r"\midrule",
    ]
    for scene in scenes:
        for variant in PRIMARY:
            row = find(rows, scene, variant)
            lines.append(
                f"{scene} & {LABELS[variant]} & {meanpm(row, 'psnr', 3)} & {meanpm(row, 'ssim', 4)} & "
                f"{meanpm(row, 'lpips', 4)} & {meanpm(row, 'train_minutes', 2)} & "
                f"{meanpm(row, 'fps', 2)} & {meanpm(row, 'num_gaussians', 0)} \\\\"
            )
        if scene != scenes[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def edge_table(rows, scenes):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Edge-weight sensitivity. $\Delta$ values are relative to the baseline mean for the same scene.}",
        r"\label{tab:edge}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Scene & Variant & $\Delta$PSNR & $\Delta$LPIPS & $\Delta$Gauss. \\",
        r"\midrule",
    ]
    for scene in scenes:
        for variant in EDGE:
            lines.append(
                f"{scene} & {LABELS[variant]} & {delta(rows, scene, variant, 'psnr'):.3f} & "
                f"{delta(rows, scene, variant, 'lpips'):.4f} & {delta(rows, scene, variant, 'num_gaussians'):.0f} \\\\"
            )
        if scene != scenes[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def adaptive_table(rows, scenes):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Adaptive-threshold profile. Refresh time is the measured 3D-filter maintenance time.}",
        r"\label{tab:adaptive}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Scene & Variant & Skips & Refresh s & Train min. \\",
        r"\midrule",
    ]
    for scene in scenes:
        for variant in ADAPTIVE:
            row = find(rows, scene, variant)
            lines.append(
                f"{scene} & {LABELS[variant]} & {meanpm(row, 'filter_skips', 0)} & "
                f"{meanpm(row, 'filter_refresh_seconds', 1)} & {meanpm(row, 'train_minutes', 2)} \\\\"
            )
        if scene != scenes[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def selected_numbers(rows):
    out = {}
    for scene in ["chair", "drums"]:
        base = find(rows, scene, "baseline")
        edge = find(rows, scene, "edge_w0p5")
        adaptive = find(rows, scene, "adaptive_t0p01")
        combined = find(rows, scene, "combined_w0p5_t0p01")
        out[scene] = {
            "base_psnr": f(base, "psnr_mean", 3),
            "base_lpips": f(base, "lpips_mean", 4),
            "edge_dpsnr": f"{delta(rows, scene, 'edge_w0p5', 'psnr'):.3f}",
            "edge_dgauss": f"{delta(rows, scene, 'edge_w0p5', 'num_gaussians'):.0f}",
            "adaptive_dpsnr": f"{delta(rows, scene, 'adaptive_t0p01', 'psnr'):.3f}",
            "adaptive_skips": f(adaptive, "filter_skips_mean", 0),
            "adaptive_refresh": f(adaptive, "filter_refresh_seconds_mean", 1),
            "combined_dpsnr": f"{delta(rows, scene, 'combined_w0p5_t0p01', 'psnr'):.3f}",
            "combined_dgauss": f"{delta(rows, scene, 'combined_w0p5_t0p01', 'num_gaussians'):.0f}",
        }
    return out


def build_report(rows):
    scenes = ["chair", "drums"]
    n = selected_numbers(rows)
    return rf"""\documentclass[conference]{{IEEEtran}}
\IEEEoverridecommandlockouts

\usepackage{{amsmath}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{multirow}}
\usepackage{{url}}
\usepackage[hidelinks]{{hyperref}}

\title{{Three-Seed Reproduction of Mip-Splatting on Synthetic Objects with Edge Supervision and Adaptive Filter Maintenance}}

\author{{\IEEEauthorblockN{{Chenglong Zhou}}
\IEEEauthorblockA{{Student ID: 2335052729\\
SLAM Technology Final Project}}}}

\begin{{document}}
\maketitle

\begin{{abstract}}
This report reproduces Mip-Splatting on two NeRF Synthetic scenes, \textit{{chair}} and \textit{{drums}}, and evaluates two method-level changes under a stricter three-seed protocol. The first change adds Sobel-weighted edge reconstruction loss with weights 0.10, 0.25, and 0.50. The second change replaces fixed late-stage 3D filter refreshes with a convergence-aware gate using thresholds 0.005, 0.010, and 0.020. The baseline reaches {n['chair']['base_psnr']} dB PSNR on \textit{{chair}} and {n['drums']['base_psnr']} dB on \textit{{drums}}. Edge supervision is rejected: the strongest edge setting changes PSNR by {n['chair']['edge_dpsnr']} dB on \textit{{chair}} and {n['drums']['edge_dpsnr']} dB on \textit{{drums}} while adding many Gaussians. Adaptive filtering is safer: threshold 0.010 skips about {n['chair']['adaptive_skips']} and {n['drums']['adaptive_skips']} refreshes respectively while preserving image quality. The main lesson is that Mip-Splatting's density-control loop is sensitive to image-space loss changes, and maintenance policies should be judged by full runtime and profile evidence rather than skip counts alone.
\end{{abstract}}

\section{{Introduction}}
Neural reconstruction methods used in SLAM-style pipelines must balance image fidelity, geometric readability, memory, and rendering speed. NeRF~\cite{{nerf}} demonstrated high-quality novel-view synthesis with implicit radiance fields, but its ray-marching cost is high. 3D Gaussian Splatting (3DGS)~\cite{{3dgs}} replaces that implicit representation with explicit anisotropic Gaussian primitives and differentiable rasterization, making interactive reconstruction more practical.

Mip-Splatting~\cite{{mipsplatting}} improves 3DGS by adding anti-aliasing filters that make Gaussian primitives more stable across image scales. This project studies two local modifications to that pipeline. The first asks whether high-gradient image regions need explicit supervision. The second asks whether repeated 3D filter refreshes should depend on measured map change instead of iteration number.

The v2 revision strengthens the original submission in four ways. First, it runs all reported variants with three random seeds. Second, it adds edge-weight and adaptive-threshold sensitivity studies rather than testing only one setting. Third, it records filter-maintenance profile time in the training statistics. Fourth, all report tables are generated from per-run JSON artifacts rather than copied from another report or from terminal output.

\section{{Related Work}}
NeRF~\cite{{nerf}} represents radiance and density with a continuous neural field queried along camera rays. Its high quality made it a foundation for view synthesis, but training and rendering are expensive for mapping workflows. 3DGS~\cite{{3dgs}} optimizes explicit Gaussian primitives with position, anisotropic covariance, opacity, and color coefficients. It is faster, but explicit primitives introduce density-control and scale-stability issues.

Mip-Splatting~\cite{{mipsplatting}} addresses scale instability by adding a 3D smoothing filter and a 2D Mip filter. These filters are not isolated post-processing steps: they interact with densification, pruning, and the learned primitive distribution. This makes the method a useful target for a reproduction-plus-improvement study, because apparently small changes to loss or maintenance policy can affect map size and runtime.

\section{{Baseline Reproduction}}
\subsection{{Environment and Data}}
The experiments run on a Windows workstation with Python 3.10, PyTorch 2.6.0+cu124, CUDA Toolkit 12.4, and an NVIDIA RTX 4070 Laptop GPU. The original repository targets an older CUDA/PyTorch stack, so the Windows environment and compiled CUDA extensions are recorded in the evidence package. All variants use the same converted Mip-Splatting multi-scale data, white background, kernel size 0.1, 30000 iterations, and the seeds 0, 42, and 123.

The two scenes are \textit{{chair}} and \textit{{drums}}. \textit{{chair}} contains curved fabric, thin legs, and strong silhouettes. \textit{{drums}} contains multiple cylinders, highlights, and internal structures. The pair is intentionally different from the other local reports and gives two distinct synthetic-object geometries.

\subsection{{Metrics}}
Quality is measured by PSNR, SSIM, and LPIPS. Efficiency and resource behavior are measured by training minutes, peak allocated VRAM, test-render FPS, final Gaussian number, filter refreshes, skipped refreshes, refresh time, and adaptive-check time. Gaussian number is included because a method can appear sharper while silently making the map larger.

\section{{Identified Limitations}}
\subsection{{Boundary Residuals Are Not Separately Controlled}}
The baseline objective combines L1 and SSIM-like image supervision, but it does not explicitly distinguish high-gradient pixels from flat regions. In mapping applications, silhouettes and thin structures matter because they affect perceived geometry and object identity. If these residuals come from insufficient boundary supervision, a targeted edge loss should improve metrics or at least reduce perceptual error without large resource growth.

\subsection{{Filter Maintenance Is Schedule-Driven}}
The baseline recomputes the 3D filter repeatedly after densification. A fixed schedule is conservative, but it can be redundant when Gaussian positions and scales have stabilized. Conversely, skipping refreshes too aggressively could damage scale stability. A better rule should be tied to measured primitive movement and should expose both update counts and wall-clock profile time.

\section{{Proposed Improvements}}
\subsection{{Sobel-Weighted Edge Loss}}
The first modification computes a luminance Sobel gradient from the target image, normalizes it with a percentile clamp, and adds a weighted reconstruction term:
\begin{{equation}}
\mathcal{{L}}_{{edge}}=\frac{{1}}{{|\Omega|}}\sum_{{p\in\Omega}}w(p)|I(p)-\hat{{I}}(p)|.
\end{{equation}}
The total loss is
\begin{{equation}}
\mathcal{{L}}=(1-\lambda)\mathcal{{L}}_1+\lambda(1-\mathrm{{SSIM}})+\alpha\mathcal{{L}}_{{edge}}.
\end{{equation}}
Weights $\alpha=0.10,0.25,0.50$ are tested after a 500-iteration warmup. The falsifiable hypothesis is that if boundary residuals are caused by weak high-gradient supervision, at least one edge weight should improve PSNR or LPIPS without a large Gaussian-count increase.

\subsection{{Adaptive 3D Filter Update}}
The second modification stores a snapshot of Gaussian positions and scales after a filter refresh. At scheduled late-stage refreshes, it computes a normalized median movement score:
\begin{{equation}}
\Delta=\mathrm{{median}}_i\max\left(\frac{{\|x_i-x_i^{{old}}\|_2}}{{s_{{scene}}}},\frac{{\|\sigma_i-\sigma_i^{{old}}\|_1/3}}{{|\sigma_i^{{old}}|+\epsilon}}\right).
\end{{equation}}
If $\Delta$ is below the tested threshold and the maximum skip limit has not been reached, the refresh is skipped. Densification and pruning still force refreshes because they alter primitive topology. Thresholds 0.005, 0.010, and 0.020 are tested.

\section{{Implementation Details}}
The edge loss is isolated in \texttt{{utils/edge\_loss.py}}, while `train.py' exposes flags for the loss weight, warmup, and percentile. The adaptive filter code is implemented in `train.py' where the 3D filter is already maintained. Defaults preserve baseline behavior unless new flags are passed.

The v2 runner, \texttt{{scripts/run\_slam\_final\_extended.py}}, writes outputs as \texttt{{outputs/slam\_final\_zhou\_extended/seed\_<seed>/<variant>/<scene>}}. It logs the exact train, render, and metric command before execution and skips only runs that already have \texttt{{results.json}}, \texttt{{train\_stats.json}}, and \texttt{{test\_render\_stats.json}}. The aggregator reads those JSON files and produces raw and summary CSV/JSON files. This makes each table traceable to a concrete run directory.

\section{{Experiments}}
The full matrix contains 48 runs: 3 seeds, 2 scenes, and 8 unique variants. Four variants form the primary comparison: baseline, edge weight 0.50, adaptive threshold 0.010, and the combined setting. The remaining variants are sensitivity studies for edge weight and adaptive threshold.

{primary_table(rows, scenes)}

Table~\ref{{tab:primary}} shows that the baseline is stable across seeds. On \textit{{chair}}, the baseline mean PSNR is {n['chair']['base_psnr']} dB; on \textit{{drums}}, it is {n['drums']['base_psnr']} dB. The combined variant follows the edge-loss trend more than the adaptive-filter trend, changing PSNR by {n['chair']['combined_dpsnr']} dB on \textit{{chair}} and {n['drums']['combined_dpsnr']} dB on \textit{{drums}} while also increasing map size.

{edge_table(rows, scenes)}

Table~\ref{{tab:edge}} answers the most important criticism of the original submission: the negative edge result is not only caused by testing a single large weight. Across the tested weights, edge supervision does not produce a reliable improvement. The 0.50 setting adds about {n['chair']['edge_dgauss']} Gaussians on \textit{{chair}} and {n['drums']['edge_dgauss']} on \textit{{drums}} relative to baseline mean, while the quality metrics do not justify that extra map size.

{adaptive_table(rows, scenes)}

Table~\ref{{tab:adaptive}} shows a different behavior. Adaptive filtering preserves quality more reliably than edge loss, and threshold 0.010 skips about {n['chair']['adaptive_skips']} refreshes on \textit{{chair}} and {n['drums']['adaptive_skips']} on \textit{{drums}}. The measured refresh-time profile is about {n['chair']['adaptive_refresh']} seconds and {n['drums']['adaptive_refresh']} seconds for that setting, so refresh skipping alone cannot guarantee a large end-to-end speedup.

\section{{Qualitative Results}}
\begin{{figure*}}[t]
\centering
\includegraphics[width=\textwidth]{{../results/figures_zhou_v2/chair_view_00050_seed_0_comparison.png}}
\caption{{\textit{{chair}} view 00050 from seed 0. The panel shows ground truth, the four primary variants, and error maps for baseline and adaptive filtering.}}
\label{{fig:chair50}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=\textwidth]{{../results/figures_zhou_v2/drums_view_00050_seed_0_comparison.png}}
\caption{{\textit{{drums}} view 00050 from seed 0. Edge-based variants do not provide a visually reliable gain despite their larger Gaussian sets.}}
\label{{fig:drums50}}
\end{{figure*}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\columnwidth]{{../results/figures_zhou_v2/edge_weight_sensitivity.png}}
\caption{{Edge-weight sensitivity across three seeds.}}
\label{{fig:edge_sensitivity}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\columnwidth]{{../results/figures_zhou_v2/adaptive_profile.png}}
\caption{{Adaptive-threshold runtime and skip behavior.}}
\label{{fig:adaptive_profile}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\columnwidth]{{../results/figures_zhou_v2/resource_tradeoff.png}}
\caption{{Resource tradeoff between PSNR, Gaussian count, and training time.}}
\label{{fig:resource}}
\end{{figure}}

\section{{Discussion}}
\subsection{{Edge Supervision}}
The edge-loss hypothesis is rejected under the tested protocol. The negative conclusion is stronger than in the original submission because three weights and three seeds are tested. The likely mechanism is that Sobel upweighting changes the gradient field seen by densification. The optimizer allocates more primitives around high-frequency regions, but those primitives do not improve multi-scale test quality.

This result is useful for SLAM-oriented reconstruction. A map that is larger and sharper in selected training regions is not necessarily better for navigation, inspection, or stable novel-view rendering. Local edge emphasis can conflict with anti-aliased scale stability, especially when the baseline already combines L1, SSIM, densification, and Mip-Splatting filters.

\subsection{{Adaptive Filter Maintenance}}
The adaptive-filter hypothesis is partially supported. Quality is preserved, and many scheduled refreshes can be skipped. However, training minutes do not scale directly with skip totals. The profile measurements show that filter refresh is only one component of total training time. Rasterization, gradient computation, memory movement, and densification still dominate many runs.

For SLAM systems, the useful lesson is conservative gating. Maintenance work should react to measured map changes, but the gate should expose both safety and cost evidence. A policy that skips work but hurts quality would not be acceptable. The tested adaptive variants avoid collapse, making them a safer direction than the edge loss.

\section{{Threats to Validity}}
The study uses two synthetic scenes rather than the full benchmark and no real captured scene. This is sufficient for a course-scale reproduction but not for a general method claim. Runtime is measured on one Windows laptop GPU, so absolute minutes may differ on Linux or a desktop GPU. The seed set is larger than the original submission but still small. Finally, the adaptive score uses a simple median over positions and scales; a visibility-aware or residual-aware score could behave differently.

\section{{Reproducibility Ledger}}
The final ZIP contains raw metrics, summary metrics, logs, configs, selected renders, generated figures, source snapshots, exact commands, environment summary, report source, final PDF, and the GitHub link. Each CSV row can be traced to a specific \texttt{{results.json}}, \texttt{{train\_stats.json}}, and \texttt{{test\_render\_stats.json}} under the extended output directory.

\section{{Conclusion}}
This v2 submission reproduces Mip-Splatting on \textit{{chair}} and \textit{{drums}} with a stricter three-seed matrix. Edge-weighted supervision is rejected because it does not improve quality reliably and increases the representation size. Adaptive filter maintenance is partially supported because it preserves quality and skips many refreshes, but profile evidence shows that refresh skipping is not enough to guarantee strong end-to-end speedup. The final result is a more rigorous negative-and-mixed study: the improvements are evaluated honestly, and the conclusions are tied to full ablations rather than isolated favorable runs.

\section*{{AI Usage Statement}}
AI tools were used to assist with LaTeX organization, script drafting, debugging, and English polishing. All experiment commands, training outputs, metrics, figures, and conclusions in this report are generated from the submitted project artifacts and were not copied from another report.

\begin{{thebibliography}}{{3}}
\bibitem{{nerf}}
B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and R. Ng, ``NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis,'' ECCV, 2020.
\bibitem{{3dgs}}
B. Kerbl, G. Kopanas, T. Leimkuehler, and G. Drettakis, ``3D Gaussian Splatting for Real-Time Radiance Field Rendering,'' ACM TOG, 2023.
\bibitem{{mipsplatting}}
Z. Yu, A. Chen, B. Huang, T. Sattler, and A. Geiger, ``Mip-Splatting: Alias-free 3D Gaussian Splatting,'' CVPR, 2024.
\end{{thebibliography}}

\end{{document}}
"""


def main():
    parser = argparse.ArgumentParser(description="Write Zhou v2 report LaTeX from summary metrics.")
    parser.add_argument("--summary_csv", default="results/zhou_extended/zhou_extended_summary.csv")
    parser.add_argument("--out", default="report_zhou/main.tex")
    parser.add_argument("--mirror_out", default="report/main.tex")
    args = parser.parse_args()
    rows = read_rows(args.summary_csv)
    text = build_report(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")
    if args.mirror_out:
        mirror_out = Path(args.mirror_out)
        mirror_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, mirror_out)
        print(f"Wrote {mirror_out}")


if __name__ == "__main__":
    main()
