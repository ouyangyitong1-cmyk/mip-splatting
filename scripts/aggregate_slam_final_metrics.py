import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "scene",
    "variant",
    "psnr",
    "ssim",
    "lpips",
    "train_minutes",
    "peak_vram_mb",
    "fps",
    "num_gaussians",
    "filter_updates",
    "filter_skips",
    "seed",
]


def load_json(path, default=None):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_rows(output_dir, variants, scenes, seed):
    rows = []
    for variant in variants:
        for scene in scenes:
            model_dir = output_dir / variant / scene
            results = load_json(model_dir / "results.json", {})
            stats = load_json(model_dir / "train_stats.json", {})
            render_stats = load_json(model_dir / "test_render_stats.json", {})
            method = next(iter(results), None)
            metrics = results.get(method, {}) if method else {}
            rows.append(
                {
                    "scene": scene,
                    "variant": variant,
                    "psnr": metrics.get("PSNR"),
                    "ssim": metrics.get("SSIM"),
                    "lpips": metrics.get("LPIPS"),
                    "train_minutes": stats.get("train_minutes"),
                    "peak_vram_mb": stats.get("peak_vram_mb"),
                    "fps": render_stats.get("fps"),
                    "num_gaussians": stats.get("num_gaussians"),
                    "filter_updates": stats.get("filter_updates"),
                    "filter_skips": stats.get("filter_skips"),
                    "seed": seed,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Aggregate SLAM final metrics into CSV and JSON.")
    parser.add_argument("--output_dir", default="outputs/slam_final")
    parser.add_argument("--scenes", nargs="+", default=["hotdog", "materials"])
    parser.add_argument("--variants", nargs="+", default=["baseline", "edge", "adaptive_filter", "combined"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv_path", default="results/slam_final_metrics.csv")
    parser.add_argument("--json_path", default="results/slam_final_metrics.json")
    args = parser.parse_args()

    rows = collect_rows(Path(args.output_dir), args.variants, args.scenes, args.seed)
    csv_path = Path(args.csv_path)
    json_path = Path(args.json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
