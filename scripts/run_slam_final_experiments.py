import argparse
import os
import subprocess
import sys
from pathlib import Path


VARIANTS = {
    "baseline": [],
    "edge": ["--edge_loss_weight", "0.5", "--edge_loss_warmup", "500", "--edge_loss_percentile", "0.9"],
    "adaptive_filter": [
        "--adaptive_filter_update",
        "--filter_delta_threshold",
        "0.01",
        "--filter_max_skip",
        "500",
    ],
    "combined": [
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
}


def run_command(cmd, log_path, env):
    print(" ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(" ".join(cmd) + "\n\n")
        log_file.flush()
        proc = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}; see {log_path}")


def output_complete(model_dir, iteration):
    return (
        (model_dir / "results.json").exists()
        and (model_dir / "test_render_stats.json").exists()
        and (model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply").exists()
    )


def main():
    parser = argparse.ArgumentParser(description="Run Boyang Zhang's Mip-NeRF 360 experiment matrix.")
    parser.add_argument("--dataset_dir", default="360_v2", help="Mip-NeRF 360 scene root.")
    parser.add_argument("--output_dir", default="outputs/slam_final_boyang", help="Experiment output root.")
    parser.add_argument("--log_dir", default="logs/slam_final_boyang", help="Training/render/metric log root.")
    parser.add_argument("--scenes", nargs="+", default=["bonsai", "counter"])
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--resolution", "-r", type=int, default=2)
    parser.add_argument("--kernel_size", type=float, default=0.1)
    parser.add_argument("--data_device", default="cuda", help="Device used for loaded training images.")
    parser.add_argument("--render_data_device", default="cpu", help="Device used for render-time loaded images.")
    parser.add_argument("--port", type=int, default=0, help="Network GUI port; zero asks Windows for a free port.")
    parser.add_argument("--densify_until_iter", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0, help="Recorded seed; train.py fixes RNG state to zero.")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--verbose", dest="quiet", action="store_false")
    parser.set_defaults(quiet=True)
    args = parser.parse_args()

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTHONNOUSERSITE", "1")

    failures = []
    for variant in args.variants:
        for scene in args.scenes:
            scene_output = Path(args.output_dir) / variant / scene
            scene_source = Path(args.dataset_dir) / scene
            if args.skip_completed and output_complete(scene_output, args.iterations):
                print(f"Skipping completed run: {variant}/{scene}", flush=True)
                continue

            common = [
                "-s",
                str(scene_source),
                "-m",
                str(scene_output),
                "--eval",
                "-r",
                str(args.resolution),
                "--kernel_size",
                str(args.kernel_size),
                "--data_device",
                args.data_device,
                "--port",
                str(args.port),
                "--iterations",
                str(args.iterations),
                "--test_iterations",
                str(args.iterations),
                "--save_iterations",
                str(args.iterations),
            ]
            if args.quiet:
                common.append("--quiet")
            if args.densify_until_iter is not None:
                common.extend(["--densify_until_iter", str(args.densify_until_iter)])

            train_cmd = [sys.executable, "train.py", *common, *VARIANTS[variant]]
            render_cmd = [
                sys.executable,
                "render.py",
                "-m",
                str(scene_output),
                "--data_device",
                args.render_data_device,
                "--skip_train",
                "--iteration",
                str(args.iterations),
            ]
            if args.quiet:
                render_cmd.append("--quiet")
            metrics_cmd = [sys.executable, "metrics.py", "-m", str(scene_output), "-r", str(args.resolution)]

            if args.dry_run:
                print(" ".join(train_cmd))
                print(" ".join(render_cmd))
                print(" ".join(metrics_cmd))
                continue

            try:
                run_command(train_cmd, Path(args.log_dir) / variant / f"{scene}_train.log", env)
                run_command(render_cmd, Path(args.log_dir) / variant / f"{scene}_render.log", env)
                run_command(metrics_cmd, Path(args.log_dir) / variant / f"{scene}_metrics.log", env)
            except Exception as exc:
                failures.append({"scene": scene, "variant": variant, "error": str(exc)})
                print(f"FAILED {variant}/{scene}: {exc}", flush=True)
                if not args.continue_on_error:
                    raise

    if failures:
        failure_path = Path(args.log_dir) / "failures.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        import json

        with failure_path.open("w", encoding="utf-8") as handle:
            json.dump(failures, handle, indent=2)
        raise RuntimeError(f"{len(failures)} run(s) failed; see {failure_path}")


if __name__ == "__main__":
    main()
