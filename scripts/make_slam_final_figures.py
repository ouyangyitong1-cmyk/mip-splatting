import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_VARIANTS = ["baseline", "edge", "adaptive_filter", "combined"]
LABELS = {
    "baseline": "Baseline",
    "edge": "Edge loss",
    "adaptive_filter": "Adaptive filter",
    "combined": "Combined",
}


def load_rgb(path, size):
    image = Image.open(path).convert("RGB")
    return image.resize(size, Image.Resampling.LANCZOS)


def error_map(pred, gt, size):
    pred_np = np.asarray(pred).astype(np.float32) / 255.0
    gt_np = np.asarray(gt).astype(np.float32) / 255.0
    err = np.abs(pred_np - gt_np).mean(axis=2)
    err = np.clip(err * 6.0, 0.0, 1.0)
    heat = np.zeros((*err.shape, 3), dtype=np.uint8)
    heat[..., 0] = (err * 255).astype(np.uint8)
    heat[..., 1] = (np.sqrt(err) * 120).astype(np.uint8)
    heat[..., 2] = ((1.0 - err) * 80).astype(np.uint8)
    return Image.fromarray(heat, "RGB").resize(size, Image.Resampling.LANCZOS)


def add_label(tile, label):
    margin = 10
    bar = 30
    canvas = Image.new("RGB", (tile.width, tile.height + bar), "white")
    canvas.paste(tile, (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 8), label, fill=(0, 0, 0))
    return canvas


def parse_view_specs(specs):
    parsed = []
    for spec in specs:
        scene, view = spec.split(":", 1)
        parsed.append((scene, int(view)))
    return parsed


def method_dir(output_dir, variant, scene, iteration):
    test_root = output_dir / variant / scene / "test"
    if iteration > 0:
        return test_root / f"ours_{iteration}"
    candidates = sorted(test_root.glob("ours_*"))
    if not candidates:
        raise FileNotFoundError(f"No rendered test directory under {test_root}")
    return candidates[-1]


def make_panel(output_dir, scene, view, size, iteration, scale, variants):
    baseline_dir = method_dir(output_dir, "baseline", scene, iteration)
    gt_path = baseline_dir / f"gt_{scale}" / f"{view:05d}.png"
    gt = load_rgb(gt_path, size)

    tiles = [add_label(gt, "Ground truth")]
    preds = {}
    for variant in variants:
        path = method_dir(output_dir, variant, scene, iteration) / f"test_preds_{scale}" / f"{view:05d}.png"
        preds[variant] = load_rgb(path, size)
        tiles.append(add_label(preds[variant], LABELS.get(variant, variant)))

    if "baseline" in preds:
        tiles.append(add_label(error_map(preds["baseline"], gt, size), "Baseline error x6"))
    if "combined" in preds:
        tiles.append(add_label(error_map(preds["combined"], gt, size), "Combined error x6"))

    gap = 8
    width = len(tiles) * size[0] + (len(tiles) - 1) * gap
    height = size[1] + 30
    panel = Image.new("RGB", (width, height), (245, 245, 245))
    x = 0
    for tile in tiles:
        panel.paste(tile, (x, 0))
        x += size[0] + gap
    return panel


def main():
    parser = argparse.ArgumentParser(description="Create fixed-view visual comparisons for Boyang Zhang's report.")
    parser.add_argument("--output_dir", default="outputs/slam_final_boyang")
    parser.add_argument("--figure_dir", default="results/figures_boyang")
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--resolution", "-r", type=int, default=2)
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--views", nargs="+", default=["bonsai:0", "bonsai:20", "counter:0", "counter:20"])
    parser.add_argument("--size", type=int, default=180)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figure_dir = Path(args.figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for scene, view in parse_view_specs(args.views):
        panel = make_panel(output_dir, scene, view, (args.size, args.size), args.iteration, args.resolution, args.variants)
        out_path = figure_dir / f"{scene}_view_{view:05d}_comparison.png"
        panel.save(out_path)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
