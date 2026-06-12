import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PRIMARY_VARIANTS = ["baseline", "edge_w0p5", "adaptive_t0p01", "combined_w0p5_t0p01"]
PANEL_LABELS = {
    "baseline": "Baseline",
    "edge_w0p5": "Edge w=0.5",
    "adaptive_t0p01": "Adaptive t=0.01",
    "combined_w0p5_t0p01": "Combined",
}
BAR_COLORS = {
    "baseline": "#4C78A8",
    "edge_w0p5": "#F58518",
    "adaptive_t0p01": "#54A24B",
    "combined_w0p5_t0p01": "#B279A2",
}


def load_summary(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else np.nan


def load_rgb(path, size):
    image = Image.open(path).convert("RGB")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def error_map(pred, gt, size):
    pred_np = np.asarray(pred).astype(np.float32) / 255.0
    gt_np = np.asarray(gt).astype(np.float32) / 255.0
    err = np.abs(pred_np - gt_np).mean(axis=2)
    err = np.clip(err * 6.0, 0.0, 1.0)
    heat = np.zeros((*err.shape, 3), dtype=np.uint8)
    heat[..., 0] = (err * 255).astype(np.uint8)
    heat[..., 1] = (np.sqrt(err) * 120).astype(np.uint8)
    heat[..., 2] = ((1.0 - err) * 80).astype(np.uint8)
    return Image.fromarray(heat, "RGB").resize((size, size), Image.Resampling.LANCZOS)


def add_label(tile, label):
    bar = 34
    canvas = Image.new("RGB", (tile.width, tile.height + bar), "white")
    canvas.paste(tile, (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), label, fill=(0, 0, 0))
    return canvas


def make_panel(output_dir, figure_dir, scene, view, seed, iteration, size):
    root = Path(output_dir) / f"seed_{seed}"
    gt_path = root / "baseline" / scene / "test" / f"ours_{iteration}" / "gt_-1" / f"{view:05d}.png"
    gt = load_rgb(gt_path, size)
    preds = {}
    tiles = [add_label(gt, "Ground truth")]
    for variant in PRIMARY_VARIANTS:
        pred_path = root / variant / scene / "test" / f"ours_{iteration}" / "test_preds_-1" / f"{view:05d}.png"
        preds[variant] = load_rgb(pred_path, size)
        tiles.append(add_label(preds[variant], PANEL_LABELS[variant]))
    tiles.append(add_label(error_map(preds["baseline"], gt, size), "Baseline error x6"))
    tiles.append(add_label(error_map(preds["adaptive_t0p01"], gt, size), "Adaptive error x6"))

    gap = 10
    width = sum(tile.width for tile in tiles) + gap * (len(tiles) - 1)
    height = max(tile.height for tile in tiles)
    panel = Image.new("RGB", (width, height), (245, 245, 245))
    x = 0
    for tile in tiles:
        panel.paste(tile, (x, 0))
        x += tile.width + gap
    out_path = Path(figure_dir) / f"{scene}_view_{view:05d}_seed_{seed}_comparison.png"
    panel.save(out_path)
    print(f"Wrote {out_path}")


def make_charts(summary_rows, figure_dir):
    import matplotlib.pyplot as plt

    figure_dir = Path(figure_dir)
    scenes = sorted({row["scene"] for row in summary_rows})
    variants = PRIMARY_VARIANTS

    for metric, ylabel, filename in [
        ("psnr", "PSNR (dB)", "primary_psnr_mean_std.png"),
        ("lpips", "LPIPS", "primary_lpips_mean_std.png"),
    ]:
        fig, axes = plt.subplots(1, len(scenes), figsize=(10, 3.2), sharey=False)
        if len(scenes) == 1:
            axes = [axes]
        for ax, scene in zip(axes, scenes):
            rows = [row for row in summary_rows if row["scene"] == scene and row["variant"] in variants]
            rows.sort(key=lambda row: variants.index(row["variant"]))
            x = np.arange(len(rows))
            means = [as_float(row, f"{metric}_mean") for row in rows]
            errs = [as_float(row, f"{metric}_std") for row in rows]
            colors = [BAR_COLORS[row["variant"]] for row in rows]
            ax.bar(x, means, yerr=errs, capsize=3, color=colors)
            ax.set_title(scene)
            ax.set_ylabel(ylabel)
            ax.set_xticks(x)
            ax.set_xticklabels([PANEL_LABELS[row["variant"]] for row in rows], rotation=25, ha="right")
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        out = figure_dir / filename
        fig.savefig(out, dpi=220)
        plt.close(fig)
        print(f"Wrote {out}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for scene in scenes:
        for row in summary_rows:
            if row["scene"] != scene or row["variant"] not in variants:
                continue
            ax.scatter(
                as_float(row, "num_gaussians_mean"),
                as_float(row, "psnr_mean"),
                s=max(30.0, as_float(row, "train_minutes_mean") * 8.0),
                color=BAR_COLORS[row["variant"]],
                alpha=0.78,
                label=f"{scene} {PANEL_LABELS[row['variant']]}",
            )
    ax.set_xlabel("Final Gaussian count (mean)")
    ax.set_ylabel("PSNR (mean dB)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = figure_dir / "resource_tradeoff.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Wrote {out}")

    fig, axes = plt.subplots(1, len(scenes), figsize=(10, 3.2), sharey=False)
    if len(scenes) == 1:
        axes = [axes]
    for ax, scene in zip(axes, scenes):
        rows = [
            row for row in summary_rows
            if row["scene"] == scene and row["variant"] in ["edge_w0p1", "edge_w0p25", "edge_w0p5"]
        ]
        rows.sort(key=lambda row: as_float(row, "edge_loss_weight"))
        x = [as_float(row, "edge_loss_weight") for row in rows]
        ax.errorbar(x, [as_float(row, "psnr_mean") for row in rows], yerr=[as_float(row, "psnr_std") for row in rows], marker="o", label="PSNR")
        ax.set_title(scene)
        ax.set_xlabel("Edge loss weight")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out = figure_dir / "edge_weight_sensitivity.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Wrote {out}")

    fig, axes = plt.subplots(1, len(scenes), figsize=(10, 3.2), sharey=False)
    if len(scenes) == 1:
        axes = [axes]
    for ax, scene in zip(axes, scenes):
        rows = [
            row for row in summary_rows
            if row["scene"] == scene and row["variant"] in ["adaptive_t0p005", "adaptive_t0p01", "adaptive_t0p02"]
        ]
        rows.sort(key=lambda row: as_float(row, "filter_delta_threshold"))
        x = [as_float(row, "filter_delta_threshold") for row in rows]
        ax.errorbar(x, [as_float(row, "train_minutes_mean") for row in rows], yerr=[as_float(row, "train_minutes_std") for row in rows], marker="o", label="train min")
        ax2 = ax.twinx()
        ax2.plot(x, [as_float(row, "filter_skips_mean") for row in rows], color="#E45756", marker="s", label="skips")
        ax.set_title(scene)
        ax.set_xlabel("Adaptive delta threshold")
        ax.set_ylabel("Train minutes")
        ax2.set_ylabel("Filter skips")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out = figure_dir / "adaptive_profile.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    parser = argparse.ArgumentParser(description="Create Zhou v2 extended figures.")
    parser.add_argument("--output_dir", default="outputs/slam_final_zhou_extended")
    parser.add_argument("--summary_csv", default="results/zhou_extended/zhou_extended_summary.csv")
    parser.add_argument("--figure_dir", default="results/figures_zhou_v2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--view_specs", nargs="+", default=["chair:50", "chair:150", "drums:50", "drums:150"])
    args = parser.parse_args()

    figure_dir = Path(args.figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.view_specs:
        scene, view = spec.split(":", 1)
        make_panel(args.output_dir, figure_dir, scene, int(view), args.seed, args.iteration, args.size)
    make_charts(load_summary(args.summary_csv), figure_dir)


if __name__ == "__main__":
    main()
