import argparse
import shutil
import subprocess
import sys
from pathlib import Path


STUDENT_NAME = "\u5468\u6210\u9f99"
PDF_NAME = f"2335052729_{STUDENT_NAME}_SLAM2026Final.pdf"
ZIP_NAME = f"2335052729_{STUDENT_NAME}_SLAM2026Final.zip"


def run(cmd, cwd, dry_run=False):
    text = " ".join(str(part) for part in cmd)
    prefix = f"[{cwd}] " if cwd else ""
    print(prefix + text, flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=cwd, check=True)


def git_text(project_root, args):
    return subprocess.check_output(["git", *args], cwd=project_root, text=True).strip()


def normalize_github_url(remote):
    remote = remote.strip()
    if remote.startswith("git@github.com:"):
        remote = "https://github.com/" + remote[len("git@github.com:"):]
    if remote.endswith(".git"):
        remote = remote[:-4]
    return remote


def preferred_remote_url(project_root):
    for remote_name in ["fork", "origin"]:
        try:
            return git_text(project_root, ["remote", "get-url", remote_name])
        except subprocess.CalledProcessError:
            continue
    raise subprocess.CalledProcessError(1, ["git", "remote", "get-url", "fork|origin"])


def write_github_link(project_root, path, dry_run=False):
    branch = git_text(project_root, ["branch", "--show-current"])
    commit = git_text(project_root, ["rev-parse", "HEAD"])
    try:
        remote = preferred_remote_url(project_root)
        repo_url = normalize_github_url(remote)
    except subprocess.CalledProcessError:
        repo_url = "<repository-url>"
    text = (
        f"GitHub branch: {repo_url}/tree/{branch}\n"
        f"Commit: {commit}\n"
        "Student: Chenglong Zhou\n"
        "Student ID: 2335052729\n"
        "Scenes: chair, drums\n"
        "Submission branch: zhou-chenglong-final-v2\n"
    )
    print(f"Write {path}", flush=True)
    if not dry_run:
        path.write_text(text, encoding="utf-8")


def compile_report(project_root, report_dir, dry_run=False):
    pdflatex = shutil.which("pdflatex")
    tectonic = shutil.which("tectonic")
    if pdflatex:
        run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], report_dir, dry_run)
        run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], report_dir, dry_run)
    elif tectonic:
        run([tectonic, "main.tex"], report_dir, dry_run)
    else:
        raise RuntimeError("Neither pdflatex nor tectonic was found on PATH.")

    src_pdf = report_dir / "main.pdf"
    dst_pdf = project_root / PDF_NAME
    print(f"Copy {src_pdf} -> {dst_pdf}", flush=True)
    if not dry_run:
        if not src_pdf.exists():
            raise FileNotFoundError(src_pdf)
        shutil.copy2(src_pdf, dst_pdf)


def main():
    parser = argparse.ArgumentParser(description="Finalize the Zhou v2 SLAM submission after the full matrix completes.")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--output_dir", default="outputs/slam_final_zhou_extended")
    parser.add_argument("--log_dir", default="logs/slam_final_zhou_extended")
    parser.add_argument("--result_dir", default="results/zhou_extended")
    parser.add_argument("--figure_dir", default="results/figures_zhou_v2")
    parser.add_argument("--package_dir", default="submission_data_zhou_v2")
    parser.add_argument("--github_link", default="GitHub_Link_Zhou.txt")
    parser.add_argument("--scenes", nargs="+", default=["chair", "drums"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123])
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--render_seed", type=int, default=0)
    parser.add_argument("--view_specs", nargs="+", default=["chair:50", "chair:150", "drums:50", "drums:150"])
    parser.add_argument("--skip_compile", action="store_true")
    parser.add_argument("--skip_validation", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    report_dir = project_root / "report_zhou"
    python = sys.executable
    github_link = project_root / args.github_link

    run(
        [
            python,
            "scripts/aggregate_slam_final_extended.py",
            "--output_dir",
            args.output_dir,
            "--result_dir",
            args.result_dir,
            "--scenes",
            *args.scenes,
            "--seeds",
            *(str(seed) for seed in args.seeds),
        ],
        project_root,
        args.dry_run,
    )
    run(
        [
            python,
            "scripts/make_slam_final_extended_figures.py",
            "--output_dir",
            args.output_dir,
            "--summary_csv",
            str(Path(args.result_dir) / "zhou_extended_summary.csv"),
            "--figure_dir",
            args.figure_dir,
            "--seed",
            str(args.render_seed),
            "--iteration",
            str(args.iteration),
            "--size",
            "320",
            "--view_specs",
            *args.view_specs,
        ],
        project_root,
        args.dry_run,
    )
    run(
        [
            python,
            "scripts/write_zhou_v2_report.py",
            "--summary_csv",
            str(Path(args.result_dir) / "zhou_extended_summary.csv"),
            "--out",
            "report_zhou/main.tex",
        ],
        project_root,
        args.dry_run,
    )
    if not args.skip_compile:
        compile_report(project_root, report_dir, args.dry_run)
    write_github_link(project_root, github_link, args.dry_run)
    run(
        [
            python,
            "scripts/package_zhou_v2.py",
            "--package_dir",
            args.package_dir,
            "--report_pdf",
            PDF_NAME,
            "--github_link",
            args.github_link,
            "--zip_path",
            ZIP_NAME,
            "--iteration",
            str(args.iteration),
            "--render_seed",
            str(args.render_seed),
            "--view_specs",
            *args.view_specs,
        ],
        project_root,
        args.dry_run,
    )
    if not args.skip_validation:
        run(
            [
                python,
                "scripts/validate_zhou_v2_submission.py",
                "--project_root",
                ".",
                "--package_dir",
                args.package_dir,
                "--zip_path",
                ZIP_NAME,
                "--pdf_path",
                PDF_NAME,
                "--github_link",
                args.github_link,
            ],
            project_root,
            args.dry_run,
        )


if __name__ == "__main__":
    main()
