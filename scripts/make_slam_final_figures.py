import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


VARIANTS = ["baseline", "edge", "adaptive_filter", "combined"]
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


def make_panel(output_dir, scene, view, size):
    model_root = output_dir / "baseline" / scene / "test" / "ours_30000"
    gt_path = model_root / "gt_-1" / f"{view:05d}.png"
    gt = load_rgb(gt_path, size)

    tiles = [add_label(gt, "Ground truth")]
    preds = {}
    for variant in VARIANTS:
        path = output_dir / variant / scene / "test" / "ours_30000" / "test_preds_-1" / f"{view:05d}.png"
        preds[variant] = load_rgb(path, size)
        tiles.append(add_label(preds[variant], LABELS[variant]))

    tiles.append(add_label(error_map(preds["baseline"], gt, size), "Baseline error x6"))
    tiles.append(add_label(error_map(preds["adaptive_filter"], gt, size), "Adaptive error x6"))

    gap = 8
    width = len(tiles) * size[0] + (len(tiles) - 1) * gap
    height = size[1] + 30
    panel = Image.new("RGB", (width, height), (245, 245, 245))
    x = 0
    for tile in tiles:
        panel.paste(tile, (x, 0))
        x += size[0] + gap
    return panel


def parse_view_specs(specs):
    views = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"Expected SCENE:VIEW, got {spec}")
        scene, view = spec.split(":", 1)
        views.append((scene, int(view)))
    return views


def main():
    parser = argparse.ArgumentParser(description="Create fixed-view visual comparisons for the SLAM final report.")
    parser.add_argument("--output_dir", default="outputs/slam_final")
    parser.add_argument("--figure_dir", default="results/figures")
    parser.add_argument("--size", type=int, default=180)
    parser.add_argument(
        "--view_specs",
        nargs="+",
        default=["hotdog:50", "hotdog:150", "materials:50", "materials:150"],
        help="Fixed report views, formatted as SCENE:VIEW_INDEX.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figure_dir = Path(args.figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    views = parse_view_specs(args.view_specs)
    for scene, view in views:
        panel = make_panel(output_dir, scene, view, (args.size, args.size))
        out_path = figure_dir / f"{scene}_view_{view:05d}_comparison.png"
        panel.save(out_path)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
