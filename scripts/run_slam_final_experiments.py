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
    print(" ".join(cmd))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(" ".join(cmd) + "\n\n")
        log_file.flush()
        proc = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Run the SLAM final Mip-Splatting experiment matrix.")
    parser.add_argument("--dataset_dir", default="multi-scale", help="Converted NeRF Synthetic data root.")
    parser.add_argument("--output_dir", default="outputs/slam_final", help="Experiment output root.")
    parser.add_argument("--log_dir", default="logs/slam_final", help="Training/render/metric log root.")
    parser.add_argument("--scenes", nargs="+", default=["mic", "ship"])
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip_completed", action="store_true", help="Skip runs whose results.json already exists.")
    parser.add_argument("--memory_safe_scenes", nargs="*", default=[], help="Scenes that need a shorter densification phase.")
    parser.add_argument("--memory_safe_densify_until_iter", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTHONNOUSERSITE", "1")

    for variant in args.variants:
        for scene in args.scenes:
            scene_output = Path(args.output_dir) / variant / scene
            scene_source = Path(args.dataset_dir) / scene
            if args.skip_completed and (scene_output / "results.json").exists():
                print(f"Skipping completed run: {variant}/{scene}")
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
                "--quiet",
            ]
            scene_extra = []
            if args.memory_safe_densify_until_iter is not None and scene in args.memory_safe_scenes:
                scene_extra = ["--densify_until_iter", str(args.memory_safe_densify_until_iter)]
            train_cmd = [sys.executable, "train.py", *common, *scene_extra, *VARIANTS[variant]]
            render_cmd = [sys.executable, "render.py", "-m", str(scene_output), "--skip_train", "--iteration", str(args.iterations), "--quiet"]
            metrics_cmd = [sys.executable, "metrics.py", "-m", str(scene_output)]

            if args.dry_run:
                print(" ".join(train_cmd))
                print(" ".join(render_cmd))
                print(" ".join(metrics_cmd))
                continue

            run_command(train_cmd, Path(args.log_dir) / variant / f"{scene}_train.log", env)
            run_command(render_cmd, Path(args.log_dir) / variant / f"{scene}_render.log", env)
            run_command(metrics_cmd, Path(args.log_dir) / variant / f"{scene}_metrics.log", env)


if __name__ == "__main__":
    main()
