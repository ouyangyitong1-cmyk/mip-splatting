import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


VARIANTS = {
    "baseline": {
        "flags": [],
        "group": "primary",
        "edge_loss_weight": 0.0,
        "filter_delta_threshold": None,
    },
    "edge_w0p1": {
        "flags": ["--edge_loss_weight", "0.1", "--edge_loss_warmup", "500", "--edge_loss_percentile", "0.9"],
        "group": "edge_ablation",
        "edge_loss_weight": 0.1,
        "filter_delta_threshold": None,
    },
    "edge_w0p25": {
        "flags": ["--edge_loss_weight", "0.25", "--edge_loss_warmup", "500", "--edge_loss_percentile", "0.9"],
        "group": "edge_ablation",
        "edge_loss_weight": 0.25,
        "filter_delta_threshold": None,
    },
    "edge_w0p5": {
        "flags": ["--edge_loss_weight", "0.5", "--edge_loss_warmup", "500", "--edge_loss_percentile", "0.9"],
        "group": "primary_edge_ablation",
        "edge_loss_weight": 0.5,
        "filter_delta_threshold": None,
    },
    "adaptive_t0p005": {
        "flags": ["--adaptive_filter_update", "--filter_delta_threshold", "0.005", "--filter_max_skip", "500"],
        "group": "adaptive_ablation",
        "edge_loss_weight": 0.0,
        "filter_delta_threshold": 0.005,
    },
    "adaptive_t0p01": {
        "flags": ["--adaptive_filter_update", "--filter_delta_threshold", "0.01", "--filter_max_skip", "500"],
        "group": "primary_adaptive_ablation",
        "edge_loss_weight": 0.0,
        "filter_delta_threshold": 0.01,
    },
    "adaptive_t0p02": {
        "flags": ["--adaptive_filter_update", "--filter_delta_threshold", "0.02", "--filter_max_skip", "500"],
        "group": "adaptive_ablation",
        "edge_loss_weight": 0.0,
        "filter_delta_threshold": 0.02,
    },
    "combined_w0p5_t0p01": {
        "flags": [
            "--edge_loss_weight",
            "0.5",
            "--edge_loss_warmup",
            "500",
            "--edge_loss_percentile",
            "0.9",
            "--adaptive_filter_update",
            "--filter_delta_threshold",
            "0.01",
            "--filter_max_skip",
            "500",
        ],
        "group": "primary",
        "edge_loss_weight": 0.5,
        "filter_delta_threshold": 0.01,
    },
}


PRIMARY_VARIANTS = ["baseline", "edge_w0p5", "adaptive_t0p01", "combined_w0p5_t0p01"]


def command_to_text(cmd):
    return " ".join(str(part) for part in cmd)


def is_complete(model_dir, iteration):
    required = [
        model_dir / "results.json",
        model_dir / "train_stats.json",
        model_dir / "test_render_stats.json",
        model_dir / "cfg_args",
        model_dir / "test" / f"ours_{iteration}" / "gt_-1",
        model_dir / "test" / f"ours_{iteration}" / "test_preds_-1",
    ]
    return all(path.exists() for path in required)


def train_complete(model_dir):
    return (model_dir / "train_stats.json").exists() and (model_dir / "cfg_args").exists()


def render_complete(model_dir, iteration):
    required = [
        model_dir / "test_render_stats.json",
        model_dir / "test" / f"ours_{iteration}" / "gt_-1",
        model_dir / "test" / f"ours_{iteration}" / "test_preds_-1",
    ]
    return all(path.exists() for path in required)


def metrics_complete(model_dir):
    return (model_dir / "results.json").exists() and (model_dir / "per_view.json").exists()


def driver_log(log_path, message):
    print(message, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def run_command(cmd, log_path, env, driver_log_path):
    driver_log(driver_log_path, command_to_text(cmd))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(command_to_text(cmd) + "\n\n")
        log_file.flush()
        proc = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    driver_log(driver_log_path, f"exit_code={proc.returncode} log={log_path}")
    return proc.returncode


def safe_rmtree(path, root):
    path = path.resolve()
    root = root.resolve()
    if root not in path.parents and path != root:
        raise RuntimeError(f"Refusing to delete outside output root: {path}")
    if path.exists():
        shutil.rmtree(path)


def write_manifest(output_dir, args):
    manifest = {
        "scenes": args.scenes,
        "seeds": args.seeds,
        "iterations": args.iterations,
        "dataset_dir": str(Path(args.dataset_dir)),
        "primary_variants": PRIMARY_VARIANTS,
        "variants": {
            name: {
                "flags": config["flags"],
                "group": config["group"],
                "edge_loss_weight": config["edge_loss_weight"],
                "filter_delta_threshold": config["filter_delta_threshold"],
            }
            for name, config in VARIANTS.items()
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run the Zhou v2 seed-aware SLAM final experiment matrix.")
    parser.add_argument("--dataset_dir", required=True, help="Converted NeRF Synthetic data root.")
    parser.add_argument("--output_dir", default="outputs/slam_final_zhou_extended")
    parser.add_argument("--log_dir", default="logs/slam_final_zhou_extended")
    parser.add_argument("--scenes", nargs="+", default=["chair", "drums"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123])
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--manifest_only", action="store_true")
    parser.add_argument("--driver_log", default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    log_dir = Path(args.log_dir)
    dataset_dir = Path(args.dataset_dir)
    driver_log_path = Path(args.driver_log) if args.driver_log else log_dir / "driver.stdout.log"
    if not args.dry_run:
        write_manifest(output_dir, args)
    driver_log(driver_log_path, f"=== Zhou v2 runner start {datetime.now().isoformat(timespec='seconds')} ===")
    driver_log(driver_log_path, command_to_text([sys.executable, *sys.argv]))
    if args.manifest_only:
        if args.dry_run:
            driver_log(driver_log_path, "Manifest-only dry run: no files were changed.")
        else:
            driver_log(driver_log_path, f"Wrote manifest only: {output_dir / 'run_manifest.json'}")
        driver_log(driver_log_path, f"=== Zhou v2 runner finished {datetime.now().isoformat(timespec='seconds')} ===")
        return

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTHONNOUSERSITE", "1")

    failures = []
    for seed in args.seeds:
        for variant in args.variants:
            variant_flags = VARIANTS[variant]["flags"]
            for scene in args.scenes:
                scene_output = output_dir / f"seed_{seed}" / variant / scene
                scene_source = dataset_dir / scene
                scene_log_dir = log_dir / f"seed_{seed}" / variant
                if not scene_source.exists():
                    raise FileNotFoundError(f"Missing scene source: {scene_source}")
                if not args.force and is_complete(scene_output, args.iterations):
                    driver_log(driver_log_path, f"Skipping complete run: seed={seed} variant={variant} scene={scene}")
                    continue

                common = [
                    "-s",
                    str(scene_source),
                    "-m",
                    str(scene_output),
                    "--eval",
                    "--white_background",
                    "--kernel_size",
                    "0.1",
                    "--iterations",
                    str(args.iterations),
                    "--test_iterations",
                    str(args.iterations),
                    "--save_iterations",
                    str(args.iterations),
                    "--seed",
                    str(seed),
                    "--quiet",
                ]
                train_cmd = [sys.executable, "train.py", *common, *variant_flags]
                render_cmd = [
                    sys.executable,
                    "render.py",
                    "-m",
                    str(scene_output),
                    "--skip_train",
                    "--iteration",
                    str(args.iterations),
                    "--quiet",
                ]
                metrics_cmd = [sys.executable, "metrics.py", "-m", str(scene_output)]

                if args.dry_run:
                    driver_log(driver_log_path, command_to_text(train_cmd))
                    driver_log(driver_log_path, command_to_text(render_cmd))
                    driver_log(driver_log_path, command_to_text(metrics_cmd))
                    continue

                if args.force or not train_complete(scene_output):
                    if scene_output.exists() and not train_complete(scene_output):
                        safe_rmtree(scene_output, output_dir)
                    run_ok = False
                    for attempt in range(args.retries + 1):
                        if attempt > 0:
                            driver_log(driver_log_path, f"Retrying train run after failure: seed={seed} variant={variant} scene={scene}")
                            safe_rmtree(scene_output, output_dir)
                        train_code = run_command(train_cmd, scene_log_dir / f"{scene}_train.log", env, driver_log_path)
                        if train_code == 0:
                            run_ok = True
                            break
                    if not run_ok:
                        failures.append({"seed": seed, "variant": variant, "scene": scene, "stage": "train"})
                        continue
                else:
                    driver_log(driver_log_path, f"Skipping completed train stage: seed={seed} variant={variant} scene={scene}")

                if args.force or not render_complete(scene_output, args.iterations):
                    if run_command(render_cmd, scene_log_dir / f"{scene}_render.log", env, driver_log_path) != 0:
                        failures.append({"seed": seed, "variant": variant, "scene": scene, "stage": "render"})
                        continue
                else:
                    driver_log(driver_log_path, f"Skipping completed render stage: seed={seed} variant={variant} scene={scene}")

                if args.force or not metrics_complete(scene_output):
                    if run_command(metrics_cmd, scene_log_dir / f"{scene}_metrics.log", env, driver_log_path) != 0:
                        failures.append({"seed": seed, "variant": variant, "scene": scene, "stage": "metrics"})
                else:
                    driver_log(driver_log_path, f"Skipping completed metrics stage: seed={seed} variant={variant} scene={scene}")

    if failures:
        failure_path = output_dir / "run_failures.json"
        with failure_path.open("w", encoding="utf-8") as handle:
            json.dump(failures, handle, indent=2)
        raise SystemExit(f"Completed with {len(failures)} failed runs; see {failure_path}")
    driver_log(driver_log_path, f"=== Zhou v2 runner finished {datetime.now().isoformat(timespec='seconds')} ===")


if __name__ == "__main__":
    main()
