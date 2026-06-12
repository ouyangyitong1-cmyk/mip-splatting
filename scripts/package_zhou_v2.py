import argparse
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


PRIMARY_VARIANTS = ["baseline", "edge_w0p5", "adaptive_t0p01", "combined_w0p5_t0p01"]
CONFIG_FILES = ["cfg_args", "results.json", "per_view.json", "train_stats.json", "test_render_stats.json", "cameras.json"]
SOURCE_FILES = [
    "train.py",
    "render.py",
    "metrics.py",
    "environment_windows.yml",
    "README_IMPROVEMENT.md",
    "utils/edge_loss.py",
    "scripts/run_slam_final_extended.py",
    "scripts/aggregate_slam_final_extended.py",
    "scripts/make_slam_final_extended_figures.py",
    "scripts/write_zhou_v2_report.py",
    "scripts/finalize_zhou_v2_submission.py",
    "scripts/package_zhou_v2.py",
    "scripts/validate_zhou_v2_submission.py",
]


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src, dst):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def ensure_clean_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_manifest(output_dir):
    with (Path(output_dir) / "run_manifest.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def resolve_from_project(project_root, path_text):
    path = Path(path_text)
    return path if path.is_absolute() else project_root / path


def write_zip(package_dir, zip_path):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_dir))
    print(f"Wrote zip archive: {zip_path}")


def environment_summary(project_root, output_dir, log_dir, result_dir, figure_dir):
    lines = [
        "# Zhou v2 Environment Summary",
        "",
        f"Python executable used for packaging: {sys.executable}",
        f"Python version: {sys.version.replace(chr(10), ' ')}",
        f"Platform: {platform.platform()}",
        f"Project root: {project_root}",
        f"Output root: {output_dir}",
        f"Log root: {log_dir}",
        f"Metric root: {result_dir}",
        f"Figure root: {figure_dir}",
    ]
    try:
        import torch

        lines += [
            f"Torch: {torch.__version__}",
            f"CUDA available: {torch.cuda.is_available()}",
            f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        ]
    except Exception as exc:
        lines.append(f"Torch summary unavailable: {exc}")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project_root, text=True).strip()
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=project_root, text=True).strip()
        lines += [f"Git branch: {branch}", f"Git commit at packaging time: {commit}"]
    except Exception as exc:
        lines.append(f"Git summary unavailable: {exc}")
    return "\n".join(lines) + "\n"


def exact_commands():
    return """# Zhou v2 SLAM Final Exact Commands

Environment setup:
conda activate mip_splatting_win
set PYTHONNOUSERSITE=1

Full extended matrix:
python scripts\\run_slam_final_extended.py --dataset_dir <converted_multi_scale_root> --output_dir outputs\\slam_final_zhou_extended --log_dir logs\\slam_final_zhou_extended --scenes chair drums --seeds 0 42 123 --iterations 30000 --retries 1

Metric aggregation:
python scripts\\aggregate_slam_final_extended.py --output_dir outputs\\slam_final_zhou_extended --result_dir results\\zhou_extended --scenes chair drums --seeds 0 42 123

Figure generation:
python scripts\\make_slam_final_extended_figures.py --output_dir outputs\\slam_final_zhou_extended --summary_csv results\\zhou_extended\\zhou_extended_summary.csv --figure_dir results\\figures_zhou_v2 --seed 0 --iteration 30000 --size 320 --view_specs chair:50 chair:150 drums:50 drums:150

Report generation:
python scripts\\write_zhou_v2_report.py --summary_csv results\\zhou_extended\\zhou_extended_summary.csv --out report_zhou\\main.tex

Report compile:
pushd report_zhou
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
popd
copy report_zhou\\main.pdf 2335052729_周成龙_SLAM2026Final.pdf

Package:
python scripts\\package_zhou_v2.py --package_dir submission_data_zhou_v2 --report_pdf 2335052729_周成龙_SLAM2026Final.pdf --github_link GitHub_Link_Zhou.txt --zip_path 2335052729_周成龙_SLAM2026Final.zip

Acceptance check:
python scripts\\validate_zhou_v2_submission.py --project_root . --package_dir submission_data_zhou_v2 --zip_path 2335052729_周成龙_SLAM2026Final.zip --pdf_path 2335052729_周成龙_SLAM2026Final.pdf --github_link GitHub_Link_Zhou.txt

One-command finalization after the matrix is complete:
python scripts\\finalize_zhou_v2_submission.py --project_root .

Every train/render/metrics subcommand executed by the matrix runner is also preserved in logs\\slam_final_zhou_extended\\driver.stdout.log and the per-run logs.
"""


def copy_configs(project_root, package_dir, output_dir, manifest):
    scenes = manifest["scenes"]
    seeds = manifest["seeds"]
    variants = list(manifest["variants"].keys())
    for seed in seeds:
        for variant in variants:
            for scene in scenes:
                run_dir = Path(output_dir) / f"seed_{seed}" / variant / scene
                target_dir = package_dir / "configs" / f"seed_{seed}" / variant / scene
                for name in CONFIG_FILES:
                    src = run_dir / name
                    if src.exists():
                        copy_file(src, target_dir / name)


def copy_selected_renders(package_dir, output_dir, seed, views, iteration):
    for spec in views:
        scene, view_text = spec.split(":", 1)
        view = int(view_text)
        base = Path(output_dir) / f"seed_{seed}" / "baseline" / scene / "test" / f"ours_{iteration}"
        gt = base / "gt_-1" / f"{view:05d}.png"
        target = package_dir / "renders" / f"seed_{seed}" / scene / f"view_{view:05d}"
        if gt.exists():
            copy_file(gt, target / f"gt_{view:05d}.png")
        for variant in PRIMARY_VARIANTS:
            pred = Path(output_dir) / f"seed_{seed}" / variant / scene / "test" / f"ours_{iteration}" / "test_preds_-1" / f"{view:05d}.png"
            if pred.exists():
                copy_file(pred, target / f"{variant}_{view:05d}.png")


def copy_sources(project_root, package_dir):
    for rel in SOURCE_FILES:
        src = Path(project_root) / rel
        if src.exists():
            copy_file(src, package_dir / "source" / rel)


def main():
    parser = argparse.ArgumentParser(description="Build the Zhou v2 evidence package directory.")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--package_dir", required=True)
    parser.add_argument("--output_dir", default="outputs/slam_final_zhou_extended")
    parser.add_argument("--log_dir", default="logs/slam_final_zhou_extended")
    parser.add_argument("--result_dir", default="results/zhou_extended")
    parser.add_argument("--figure_dir", default="results/figures_zhou_v2")
    parser.add_argument("--report_tex", default="report_zhou/main.tex")
    parser.add_argument("--report_pdf", required=True)
    parser.add_argument("--github_link", required=True)
    parser.add_argument("--zip_path", default="2335052729_周成龙_SLAM2026Final.zip")
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--render_seed", type=int, default=0)
    parser.add_argument("--view_specs", nargs="+", default=["chair:50", "chair:150", "drums:50", "drums:150"])
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    package_dir = Path(args.package_dir).resolve()
    output_dir = (project_root / args.output_dir).resolve()
    log_dir = (project_root / args.log_dir).resolve()
    result_dir = (project_root / args.result_dir).resolve()
    figure_dir = (project_root / args.figure_dir).resolve()
    report_pdf = resolve_from_project(project_root, args.report_pdf)
    github_link = resolve_from_project(project_root, args.github_link)
    zip_path = resolve_from_project(project_root, args.zip_path)
    ensure_clean_dir(package_dir)
    manifest = load_manifest(output_dir)

    copy_tree(result_dir, package_dir / "metrics")
    copy_tree(log_dir, package_dir / "logs" / "slam_final_zhou_extended")
    copy_tree(figure_dir, package_dir / "figures" / "figures_zhou_v2")
    copy_file(output_dir / "run_manifest.json", package_dir / "commands" / "run_manifest.json")
    write_text(package_dir / "commands" / "exact_commands.txt", exact_commands())
    write_text(
        package_dir / "commands" / "environment_summary.txt",
        environment_summary(project_root, output_dir, log_dir, result_dir, figure_dir),
    )
    copy_configs(project_root, package_dir, output_dir, manifest)
    copy_selected_renders(package_dir, output_dir, args.render_seed, args.view_specs, args.iteration)
    copy_sources(project_root, package_dir)
    copy_file(project_root / args.report_tex, package_dir / "report" / "main.tex")
    copy_file(report_pdf, package_dir / "report" / report_pdf.name)
    copy_file(report_pdf, package_dir / report_pdf.name)
    copy_file(project_root / "README_IMPROVEMENT.md", package_dir / "README_IMPROVEMENT.md")
    copy_file(github_link, package_dir / "GitHub_Link_Zhou.txt")
    write_zip(package_dir, zip_path)
    print(f"Wrote package directory: {package_dir}")


if __name__ == "__main__":
    main()
