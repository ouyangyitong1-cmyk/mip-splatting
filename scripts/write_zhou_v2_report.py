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

The v2 runner, \texttt{{scripts/run\_slam\_final\_extended.py}}, writes one directory per seed, variant, and scene. It logs the exact train, render, and metric command before execution and skips only runs that already have \texttt{{results.json}}, \texttt{{train\_stats.json}}, and \texttt{{test\_render\_stats.json}}. The aggregator reads those JSON files and produces raw and summary CSV/JSON files. This makes each table traceable to a concrete run directory.

\section{{Reproduction Protocol Audit}}
\subsection{{Scene Non-Overlap and Object Choice}}
The submitted scene pair is deliberately restricted to \textit{{chair}} and \textit{{drums}}. This is not only a convenience choice; it is part of the academic control for this revision. Several local reports use other objects or outdoor captures, so reusing those scenes would make the narrative and visual evidence look too similar. The chosen pair has two useful properties. First, both scenes are synthetic objects with known camera splits and stable white-background evaluation, so they can be reproduced without changing the original data conversion path. Second, they stress different aspects of a Gaussian representation. \textit{{chair}} contains fabric, thin supports, and silhouette boundaries. \textit{{drums}} has specular rings, cylinders, rods, and repeated internal structures. A method that only works on one of them is therefore not presented as a general fix.

The baseline is treated as the control condition rather than as a placeholder. Each seed writes its own model directory, command logs, train statistics, render statistics, and metric output. No row in the final tables is transferred from the earlier submission or from another student's report. This matters because the final conclusions are negative and mixed: the report must show that those conclusions come from the same implementation and hardware path as the proposed changes.

\subsection{{Run Matrix and Traceability}}
The full matrix contains 48 runs. For each scene and seed, the baseline is paired with seven modified settings: three edge weights, three adaptive thresholds, and one combined setting. The raw table contains one row per run. The summary table then groups rows by scene and variant and reports mean and standard deviation across seeds. The final package also keeps the three source JSON files for every row: \texttt{{results.json}} for PSNR/SSIM/LPIPS, \texttt{{train\_stats.json}} for training time, VRAM, Gaussian number, and filter profile values, and \texttt{{test\_render\_stats.json}} for render FPS.

This design removes two common weaknesses in course reproductions. First, it prevents accidental cherry picking: if one seed gives a favorable result, the mean and standard deviation still expose the trend across all seeds. Second, it separates quality and resource evidence. A method can improve an image metric while creating many more primitives or increasing runtime. The raw data therefore records both the reconstruction score and the representation cost.

\subsection{{Success Criteria}}
The hypotheses are intentionally falsifiable. The edge-loss hypothesis is considered supported only if at least one weight improves PSNR or LPIPS without a large increase in Gaussian number. A visual difference alone is not enough because edge emphasis can make an image look locally sharper while reducing multi-view stability. The adaptive-filter hypothesis is considered supported only if quality is preserved and the profile data explains the runtime change. Skip totals alone are not treated as speedup: a skipped refresh only matters if the saved maintenance work is large relative to the full training loop.

\section{{Implementation Audit}}
\subsection{{Edge Loss Integration}}
The Sobel term is added after the default reconstruction loss, not by replacing the baseline objective. This preserves the original Mip-Splatting loss path and makes the modification easy to disable. The warmup keeps early optimization close to the baseline during the unstable initialization phase. The percentile clamp prevents a small number of very large gradients from dominating the loss map. Even with those precautions, the result is negative, which suggests that the failure is not only caused by an obvious implementation error.

\subsection{{Adaptive Filter Gate}}
The adaptive gate compares current Gaussian positions and scales with a stored snapshot. Densification and pruning invalidate the snapshot because the primitive set changes. After a refresh, the new snapshot becomes the reference for later scheduled decisions. This is intentionally conservative. It does not attempt to predict every camera's aliasing behavior; it only asks whether the global primitive distribution has changed enough to justify a maintenance refresh. The profile fields record scheduled refreshes, skipped refreshes, measured refresh seconds, adaptive checks, and adaptive-check seconds.

\subsection{{Why Profile Time Is Necessary}}
The original submission observed that adaptive filtering can preserve quality but does not always reduce wall-clock time. The v2 revision turns that observation into a measurable question. If refresh seconds are small compared with rasterization, gradient computation, data movement, or densification, then even a large skip total will not produce a large speedup. Conversely, if refresh time is large and skips do not hurt PSNR/LPIPS, the method becomes a useful resource policy. This is why the report includes both skip totals and refresh seconds rather than only listing filter updates.

\section{{Experiments}}
The full matrix contains 48 runs: 3 seeds, 2 scenes, and 8 unique variants. Four variants form the primary comparison: baseline, edge weight 0.50, adaptive threshold 0.010, and the combined setting. The remaining variants are sensitivity studies for edge weight and adaptive threshold.

{primary_table(rows, scenes)}

Table~\ref{{tab:primary}} shows that the baseline is stable across seeds. On \textit{{chair}}, the baseline mean PSNR is {n['chair']['base_psnr']} dB; on \textit{{drums}}, it is {n['drums']['base_psnr']} dB. The combined variant follows the edge-loss trend more than the adaptive-filter trend, changing PSNR by {n['chair']['combined_dpsnr']} dB on \textit{{chair}} and {n['drums']['combined_dpsnr']} dB on \textit{{drums}} while also increasing map size.

{edge_table(rows, scenes)}

Table~\ref{{tab:edge}} answers the most important criticism of the original submission: the negative edge result is not only caused by testing a single large weight. Across the tested weights, edge supervision does not produce a reliable improvement. The 0.50 setting adds about {n['chair']['edge_dgauss']} Gaussians on \textit{{chair}} and {n['drums']['edge_dgauss']} on \textit{{drums}} relative to baseline mean, while the quality metrics do not justify that extra map size.

{adaptive_table(rows, scenes)}

Table~\ref{{tab:adaptive}} shows a different behavior. Adaptive filtering preserves quality more reliably than edge loss, and threshold 0.010 skips about {n['chair']['adaptive_skips']} refreshes on \textit{{chair}} and {n['drums']['adaptive_skips']} on \textit{{drums}}. The measured refresh-time profile is about {n['chair']['adaptive_refresh']} seconds and {n['drums']['adaptive_refresh']} seconds for that setting, so refresh skipping alone cannot guarantee a large end-to-end speedup.

\subsection{{Reading the Primary Matrix}}
The primary matrix supports a clear hierarchy among the tested ideas. Baseline remains the strongest quality-resource reference. The edge-only variant reduces PSNR on both scenes and increases the final Gaussian number. The adaptive-only variant is much closer to baseline quality and often changes resource behavior without producing a visible reconstruction failure. The combined variant is not a rescue of the edge term. Its quality follows the edge-only direction, while its filter profile follows the adaptive mechanism. This separation is useful because it shows that the two code changes interact but do not cancel each other's weaknesses.

The standard deviations are also important. On \textit{{chair}}, the baseline PSNR standard deviation is small, so the edge-weight reduction cannot be dismissed as seed noise. On \textit{{drums}}, the absolute PSNR values are lower and the scene is more difficult, but the edge trend is still negative at the tested weights. The adaptive variants have small quality variation across seeds, which supports the claim that the gate is conservative. Their runtime differences should be read more carefully because Windows process scheduling and GPU state can introduce minute-level variation.

\subsection{{Edge Weight Sensitivity}}
The edge ablation directly addresses the concern that the original weight was too large. If weight 0.50 were the only tested setting, the negative result could be explained as simple over-weighting. The v2 matrix shows a smoother pattern: reducing the weight lowers the resource penalty, but it still does not create a reliable quality gain. This means the mechanism is not simply ``too much edge loss.'' The added Sobel term changes how optimization and densification allocate capacity. Smaller weights reduce the damage, but the method still fails the predeclared success criterion.

\subsection{{Adaptive Threshold Sensitivity}}
The adaptive threshold ablation shows a safer kind of sensitivity. Thresholds 0.005, 0.010, and 0.020 all preserve image quality within a small band. The higher thresholds skip more scheduled work, but the wall-clock time does not decrease in direct proportion to skip totals. This is the central profile finding. The adaptive gate is a correctness-preserving maintenance policy, but on this hardware the saved refresh work is not the only large cost. The implementation therefore supports the safety part of the hypothesis more strongly than the speedup part.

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

\begin{{figure*}}[t]
\centering
\includegraphics[width=\textwidth]{{../results/figures_zhou_v2/chair_view_00150_seed_0_comparison.png}}
\caption{{\textit{{chair}} view 00150 from seed 0. A second view is included to avoid judging the method from a single favorable camera.}}
\label{{fig:chair150}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=\textwidth]{{../results/figures_zhou_v2/drums_view_00150_seed_0_comparison.png}}
\caption{{\textit{{drums}} view 00150 from seed 0. The difficult internal structures remain stable under adaptive filtering but are not improved by edge emphasis.}}
\label{{fig:drums150}}
\end{{figure*}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\columnwidth]{{../results/figures_zhou_v2/primary_psnr_mean_std.png}}
\caption{{Primary PSNR mean and standard deviation over three seeds.}}
\label{{fig:primary_psnr}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\columnwidth]{{../results/figures_zhou_v2/primary_lpips_mean_std.png}}
\caption{{Primary LPIPS mean and standard deviation over three seeds. Lower is better.}}
\label{{fig:primary_lpips}}
\end{{figure}}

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

\subsection{{Visual Evidence}}
Figures~\ref{{fig:chair50}}--\ref{{fig:drums150}} show two fixed views per scene. The panels include ground truth, all primary variants, and error maps for the baseline and adaptive result. The most important observation is not that the differences are dramatic. In fact, the visual differences are often subtle because the baseline already reconstructs these scenes well. The useful evidence is that edge supervision does not systematically remove the dominant residuals. In several regions it keeps local contrast but changes nearby structure or leaves the same error pattern visible.

The adaptive result is visually close to the baseline. This supports the quantitative reading: the gate can skip many refreshes without obviously damaging scale-stable rendering. The lack of visible improvement is also expected. Adaptive filtering is a maintenance policy, not a new appearance model. Its goal is to preserve quality while reducing unnecessary work, so success should be judged by quality preservation and measured cost rather than by sharper images.

\subsection{{Chart Evidence}}
Figures~\ref{{fig:primary_psnr}} and~\ref{{fig:primary_lpips}} summarize the primary quality metrics. They show that the edge and combined variants move in the wrong direction on both scenes, while adaptive filtering stays near baseline. Figure~\ref{{fig:edge_sensitivity}} then shows that this conclusion is not tied to one weight. Figure~\ref{{fig:adaptive_profile}} shows why skip totals need profile context. Figure~\ref{{fig:resource}} combines PSNR, Gaussian number, and training time, making the cost of edge supervision visible.

\section{{Scene-Level Diagnosis}}
\subsection{{Chair}}
The \textit{{chair}} scene is the easier of the two in absolute PSNR, but it is useful for boundary behavior. Thin supports and high-contrast silhouettes make edge supervision attractive at first glance. The experiments reject that intuition. The edge variants allocate more Gaussian primitives yet do not improve the reported metrics. The error maps suggest that high-gradient emphasis does not only sharpen the target boundary; it also changes how the optimizer distributes primitives around nearby textured regions. The adaptive gate behaves safely on this scene. It changes refresh behavior and profile time while preserving the high baseline score.

\subsection{{Drums}}
The \textit{{drums}} scene has lower PSNR and more complex internal structure. This makes it a better stress test for false improvements. If an edge term only improves already easy boundaries, it should not be considered a robust method. The edge variants again fail to improve the mean score. The combined variant inherits the larger-map behavior of edge supervision and does not recover the lost quality. Adaptive filtering is again safer: quality remains close to baseline, but the speed advantage is modest. The scene therefore supports the same broad conclusion as \textit{{chair}} from a harder geometry.

\section{{Failure Case Accounting}}
\subsection{{Metric-Level Failure}}
The edge-loss result is classified as a failure before looking at any single attractive crop. This is important because high-gradient losses can create a misleading local impression. A boundary may look slightly crisper in one view while the multi-view representation becomes less efficient or less stable. The report therefore treats PSNR, SSIM, LPIPS, and Gaussian count as a joint decision. In the final summary, edge supervision does not improve the quality metrics enough to offset the larger representation. The failure is visible at weight 0.50, and the sensitivity study shows that lowering the weight does not turn the method into a reliable positive result.

The combined setting is another useful failure case. If the adaptive gate solved the weakness of the edge loss, the combined variant would recover baseline quality while keeping some maintenance savings. Instead, it follows the edge-loss quality trend. This means the negative result is not caused by filter scheduling alone. The appearance loss changes optimization pressure early enough that the later maintenance policy cannot fully undo the resulting primitive allocation.

\subsection{{Resource-Level Failure}}
The resource evidence is as important as the image metrics. In an explicit Gaussian map, the final primitive count is not a secondary number; it affects memory, rendering, storage, and any downstream map operation. Edge supervision increases the number of primitives while failing to improve reconstruction quality. From a SLAM perspective, this is a poor tradeoff even if some boundaries look subjectively sharper. A useful improvement should either raise quality at comparable map size or reduce resource cost at comparable quality. The tested edge term does neither.

The adaptive variants show a different resource story. They do not make the reconstruction sharper, but they preserve quality while changing refresh behavior. Their limitation is that skipped refreshes are not the same as saved wall-clock time. The profile fields show that refresh maintenance is measurable but only one part of the training loop. This distinction prevents the report from overstating the adaptive result. The gate is a promising safety mechanism, not a proven global accelerator.

\subsection{{Decision Boundary for the Final Claim}}
The final claim is deliberately narrow. It does not say that all edge-aware reconstruction is ineffective, and it does not say that adaptive maintenance will always be fast. It says that, under this code path, data split, hardware, and three-seed matrix, the direct Sobel-weighted loss should be rejected while the primitive-change gate remains a conservative partial improvement. The distinction matters for a course final project because the goal is not to make every proposed idea look successful. The goal is to produce a reproducible engineering judgment from real runs. The negative result is therefore part of the contribution: it identifies a plausible modification that should not be adopted without a better mechanism.

\section{{Discussion}}
\subsection{{Edge Supervision}}
The edge-loss hypothesis is rejected under the tested protocol. The negative conclusion is stronger than in the original submission because three weights and three seeds are tested. The likely mechanism is that Sobel upweighting changes the gradient field seen by densification. The optimizer allocates more primitives around high-frequency regions, but those primitives do not improve multi-scale test quality.

This result is useful for SLAM-oriented reconstruction. A map that is larger and sharper in selected training regions is not necessarily better for navigation, inspection, or stable novel-view rendering. Local edge emphasis can conflict with anti-aliased scale stability, especially when the baseline already combines L1, SSIM, densification, and Mip-Splatting filters.

\subsection{{Adaptive Filter Maintenance}}
The adaptive-filter hypothesis is partially supported. Quality is preserved, and many scheduled refreshes can be skipped. However, training minutes do not scale directly with skip totals. The profile measurements show that filter refresh is only one component of total training time. Rasterization, gradient computation, memory movement, and densification still dominate many runs.

For SLAM systems, the useful lesson is conservative gating. Maintenance work should react to measured map changes, but the gate should expose both safety and cost evidence. A policy that skips work but hurts quality would not be acceptable. The tested adaptive variants avoid collapse, making them a safer direction than the edge loss.

\subsection{{Why the Negative Result Matters}}
Negative results are useful only when the experiment is strong enough to rule out simple alternative explanations. This revision addresses three such explanations. First, the result is not based on a single seed. Second, the result is not based on a single edge weight. Third, the result is not based on one scene. Across these controls, edge supervision remains unattractive. The method increases representation size and fails to improve the reconstruction metrics. The conclusion is therefore not that edge information is always useless, but that this direct Sobel-weighted image loss is not a good modification for this Mip-Splatting setup.

\subsection{{What the Adaptive Result Does and Does Not Prove}}
The adaptive result should also be interpreted carefully. It proves that a simple primitive-change gate can preserve quality in the tested scenes. It does not prove a universal speedup. The profile data shows that refresh work is measurable but not always dominant. A stronger version would need a more detailed cost model, perhaps considering camera visibility, screen-space footprint, or recent residual changes. The present gate is useful because it is conservative and easy to audit, but it is not the final form of a deployment policy.

\subsection{{Relation to SLAM-Style Mapping}}
In a SLAM-style setting, a reconstruction method should be stable under repeated observations and resource constraints. The edge loss fails this practical test because it makes the map larger without improving view synthesis. A larger map can also make downstream operations more expensive. The adaptive gate is more compatible with mapping requirements: it tries to avoid unnecessary maintenance while keeping the rendered output close to baseline. This difference is why the report rejects one hypothesis but keeps the other as a partial positive direction.

\section{{Threats to Validity}}
The study uses two synthetic scenes rather than the full benchmark and no real captured scene. This is sufficient for a course-scale reproduction but not for a general method claim. Runtime is measured on one Windows laptop GPU, so absolute minutes may differ on Linux or a desktop GPU. The seed set is larger than the original submission but still small. Finally, the adaptive score uses a simple median over positions and scales; a visibility-aware or residual-aware score could behave differently.

\subsection{{Measurement Threats}}
Windows GPU timing has noise. Background display work, driver state, and thermal behavior can shift minute-level training times. The report therefore does not overclaim small runtime changes. Quality metrics are more stable because they are computed from saved renders. LPIPS also depends on the installed model weights and library version, which is why the environment summary is preserved in the package.

\subsection{{Method Threats}}
The edge-loss implementation uses Sobel gradients from the target image. Other boundary losses could use learned perceptual boundaries, semantic masks, or depth discontinuities. This report does not reject those broader possibilities. It only rejects the tested Sobel-weighted reconstruction term under the stated settings. Similarly, the adaptive gate uses a global median movement score. A local, visibility-aware gate could behave differently on scenes where only a small subset of primitives keeps moving.

\section{{Reproducibility Ledger}}
The final ZIP contains raw metrics, summary metrics, logs, configs, selected renders, generated figures, source snapshots, exact commands, environment summary, report source, final PDF, and the GitHub link. Each CSV row can be traced to a specific \texttt{{results.json}}, \texttt{{train\_stats.json}}, and \texttt{{test\_render\_stats.json}} under the extended output directory.

\subsection{{Package Contents}}
The evidence package is intentionally redundant. Metrics are stored as raw CSV/JSON and summary CSV/JSON. Logs are stored by seed, variant, and scene. Config snapshots preserve \texttt{{cfg\_args}}, camera files, and the per-run metric JSON files. Figures are generated from saved renders rather than from external screenshots. The selected render folder contains ground truth and primary-variant predictions for fixed views. The source folder contains the modified training loop, edge-loss utility, experiment runner, aggregator, figure script, report generator, package builder, validator, and environment files.

\subsection{{Audit Path}}
The intended audit path is simple. A reviewer can start from a row in \texttt{{zhou\_extended\_raw.csv}}, follow the three JSON paths listed in that row, and verify that PSNR, SSIM, LPIPS, training minutes, VRAM, FPS, Gaussian number, filter updates, skip totals, and profile seconds match the source artifacts. The summary tables are then computed by grouping those raw rows by scene and variant. The final report uses the summary CSV as its only numeric table source. This prevents manual table rewriting from changing the evidence.

\subsection{{Exact Commands}}
The package includes exact commands for the matrix run, aggregation, figure generation, report generation, PDF compilation, packaging, and validation. The commands use generic dataset placeholders where a local path would not be portable. The real execution logs still preserve the local paths used on this workstation, because those are part of the provenance of the submitted results. This combination keeps the public instructions readable while retaining the exact local evidence.

\section{{Conclusion}}
This v2 submission reproduces Mip-Splatting on \textit{{chair}} and \textit{{drums}} with a stricter three-seed matrix. Edge-weighted supervision is rejected because it does not improve quality reliably and increases the representation size. Adaptive filter maintenance is partially supported because it preserves quality and skips many refreshes, but profile evidence shows that refresh skipping is not enough to guarantee strong end-to-end speedup. The final result is a more rigorous negative-and-mixed study: the improvements are evaluated honestly, and the conclusions are tied to full ablations rather than isolated favorable runs.

The revised package directly addresses the main weaknesses of the first submission. It adds the required AI usage disclosure, uses the required README name, removes hard-coded personal paths from the reproducible command summary, eliminates the unused reference issue, expands the experiment matrix to three seeds, adds edge-weight and adaptive-threshold ablations, records filter-maintenance profile data, and validates the final ZIP structure with a script. The submitted conclusion is therefore stronger even though the proposed edge method fails: the failure is supported by a more complete experiment rather than by an isolated run.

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
