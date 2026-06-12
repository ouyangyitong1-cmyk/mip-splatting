import argparse
import csv
import json
import statistics
from pathlib import Path


RAW_FIELDS = [
    "seed",
    "scene",
    "variant",
    "variant_group",
    "edge_loss_weight",
    "adaptive_filter_update",
    "filter_delta_threshold",
    "psnr",
    "ssim",
    "lpips",
    "train_minutes",
    "train_seconds",
    "peak_vram_mb",
    "fps",
    "num_gaussians",
    "filter_updates",
    "filter_skips",
    "filter_refresh_calls",
    "filter_refresh_seconds",
    "adaptive_checks",
    "adaptive_check_seconds",
    "filter_refresh_reasons",
    "results_json",
    "train_stats_json",
    "test_render_stats_json",
]

METRICS = [
    "psnr",
    "ssim",
    "lpips",
    "train_minutes",
    "peak_vram_mb",
    "fps",
    "num_gaussians",
    "filter_updates",
    "filter_skips",
    "filter_refresh_calls",
    "filter_refresh_seconds",
    "adaptive_checks",
    "adaptive_check_seconds",
]

PRIMARY_VARIANTS = ["baseline", "edge_w0p5", "adaptive_t0p01", "combined_w0p5_t0p01"]
EDGE_VARIANTS = ["baseline", "edge_w0p1", "edge_w0p25", "edge_w0p5"]
ADAPTIVE_VARIANTS = ["baseline", "adaptive_t0p005", "adaptive_t0p01", "adaptive_t0p02"]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_values(results):
    method = next(iter(results), None)
    if not method:
        return {}
    return results.get(method, {})


def variant_metadata(variant, manifest):
    config = manifest.get("variants", {}).get(variant, {})
    return {
        "variant_group": config.get("group", ""),
        "edge_loss_weight": config.get("edge_loss_weight"),
        "filter_delta_threshold": config.get("filter_delta_threshold"),
    }


def collect_raw(output_dir, scenes, variants, seeds, manifest):
    rows = []
    for seed in seeds:
        for variant in variants:
            meta = variant_metadata(variant, manifest)
            for scene in scenes:
                model_dir = output_dir / f"seed_{seed}" / variant / scene
                results_path = model_dir / "results.json"
                train_stats_path = model_dir / "train_stats.json"
                render_stats_path = model_dir / "test_render_stats.json"
                results = load_json(results_path)
                train_stats = load_json(train_stats_path)
                render_stats = load_json(render_stats_path)
                metrics = metric_values(results)
                train_minutes = train_stats.get("train_minutes")
                row = {
                    "seed": seed,
                    "scene": scene,
                    "variant": variant,
                    "variant_group": meta["variant_group"],
                    "edge_loss_weight": train_stats.get("edge_loss_weight", meta["edge_loss_weight"]),
                    "adaptive_filter_update": train_stats.get("adaptive_filter_update"),
                    "filter_delta_threshold": train_stats.get("filter_delta_threshold", meta["filter_delta_threshold"]),
                    "psnr": metrics.get("PSNR"),
                    "ssim": metrics.get("SSIM"),
                    "lpips": metrics.get("LPIPS"),
                    "train_minutes": train_minutes,
                    "train_seconds": train_minutes * 60.0 if train_minutes is not None else None,
                    "peak_vram_mb": train_stats.get("peak_vram_mb"),
                    "fps": render_stats.get("fps"),
                    "num_gaussians": train_stats.get("num_gaussians"),
                    "filter_updates": train_stats.get("filter_updates"),
                    "filter_skips": train_stats.get("filter_skips"),
                    "filter_refresh_calls": train_stats.get("filter_refresh_calls"),
                    "filter_refresh_seconds": train_stats.get("filter_refresh_seconds"),
                    "adaptive_checks": train_stats.get("adaptive_checks"),
                    "adaptive_check_seconds": train_stats.get("adaptive_check_seconds"),
                    "filter_refresh_reasons": json.dumps(train_stats.get("refresh_reasons", {}), sort_keys=True),
                    "results_json": str(results_path),
                    "train_stats_json": str(train_stats_path),
                    "test_render_stats_json": str(render_stats_path),
                }
                rows.append(row)
    return rows


def mean(values):
    return statistics.fmean(values) if values else None


def std(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(raw_rows, variants):
    summary = []
    for scene in sorted({row["scene"] for row in raw_rows}):
        for variant in variants:
            group = [row for row in raw_rows if row["scene"] == scene and row["variant"] == variant]
            if not group:
                continue
            out = {
                "scene": scene,
                "variant": variant,
                "n": len(group),
                "seeds": ",".join(str(row["seed"]) for row in sorted(group, key=lambda item: int(item["seed"]))),
                "variant_group": group[0]["variant_group"],
                "edge_loss_weight": group[0]["edge_loss_weight"],
                "adaptive_filter_update": group[0]["adaptive_filter_update"],
                "filter_delta_threshold": group[0]["filter_delta_threshold"],
            }
            for metric in METRICS:
                values = [float(row[metric]) for row in group if row[metric] not in (None, "")]
                out[f"{metric}_mean"] = mean(values)
                out[f"{metric}_std"] = std(values)
            summary.append(out)
    return summary


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Aggregate Zhou v2 extended SLAM final metrics.")
    parser.add_argument("--output_dir", default="outputs/slam_final_zhou_extended")
    parser.add_argument("--scenes", nargs="+", default=["chair", "drums"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "baseline",
            "edge_w0p1",
            "edge_w0p25",
            "edge_w0p5",
            "adaptive_t0p005",
            "adaptive_t0p01",
            "adaptive_t0p02",
            "combined_w0p5_t0p01",
        ],
    )
    parser.add_argument("--result_dir", default="results/zhou_extended")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    result_dir = Path(args.result_dir)
    manifest_path = output_dir / "run_manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    raw_rows = collect_raw(output_dir, args.scenes, args.variants, args.seeds, manifest)
    summary_rows = summarize(raw_rows, args.variants)
    primary_rows = [row for row in summary_rows if row["variant"] in PRIMARY_VARIANTS]
    edge_rows = [row for row in summary_rows if row["variant"] in EDGE_VARIANTS]
    adaptive_rows = [row for row in summary_rows if row["variant"] in ADAPTIVE_VARIANTS]

    summary_fields = list(summary_rows[0].keys()) if summary_rows else []
    write_csv(result_dir / "zhou_extended_raw.csv", raw_rows, RAW_FIELDS)
    write_json(result_dir / "zhou_extended_raw.json", raw_rows)
    write_csv(result_dir / "zhou_extended_summary.csv", summary_rows, summary_fields)
    write_json(result_dir / "zhou_extended_summary.json", summary_rows)
    write_csv(result_dir / "zhou_primary_summary.csv", primary_rows, summary_fields)
    write_csv(result_dir / "zhou_edge_weight_ablation.csv", edge_rows, summary_fields)
    write_csv(result_dir / "zhou_adaptive_threshold_ablation.csv", adaptive_rows, summary_fields)
    print(f"Wrote extended metrics to {result_dir}")


if __name__ == "__main__":
    main()
