import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path


SCENES = ["chair", "drums"]
SEEDS = [0, 42, 123]
VARIANTS = [
    "baseline",
    "edge_w0p1",
    "edge_w0p25",
    "edge_w0p5",
    "adaptive_t0p005",
    "adaptive_t0p01",
    "adaptive_t0p02",
    "combined_w0p5_t0p01",
]
PRIMARY_VARIANTS = ["baseline", "edge_w0p5", "adaptive_t0p01", "combined_w0p5_t0p01"]
EDGE_VARIANTS = ["baseline", "edge_w0p1", "edge_w0p25", "edge_w0p5"]
ADAPTIVE_VARIANTS = ["baseline", "adaptive_t0p005", "adaptive_t0p01", "adaptive_t0p02"]
BANNED_REPORT_SCENES = ["lego", "ficus", "bonsai", "counter", "room", "kitchen", "bicycle", "flowers"]
STUDENT_NAME = "\u5468\u6210\u9f99"
PDF_NAME = f"2335052729_{STUDENT_NAME}_SLAM2026Final.pdf"
ZIP_NAME = f"2335052729_{STUDENT_NAME}_SLAM2026Final.zip"


class Checker:
    def __init__(self):
        self.failures = []
        self.warnings = []

    def check(self, name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        suffix = f" - {detail}" if detail else ""
        print(f"{status}: {name}{suffix}")
        if not ok:
            self.failures.append((name, detail))

    def warn(self, name, detail=""):
        suffix = f" - {detail}" if detail else ""
        print(f"WARN: {name}{suffix}")
        self.warnings.append((name, detail))


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def metric_values(results):
    method = next(iter(results), None)
    return results.get(method, {}) if method else {}


def almost_equal(a, b, tol=1e-6):
    if a in (None, "") and b in (None, ""):
        return True
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def resolve(project_root, path_text):
    path = Path(path_text)
    return path if path.is_absolute() else project_root / path


def pdf_page_count(path):
    path = Path(path)
    try:
        import PyPDF2

        return len(PyPDF2.PdfReader(str(path)).pages)
    except Exception:
        pass
    try:
        import pypdf

        return len(pypdf.PdfReader(str(path)).pages)
    except Exception:
        pass
    data = path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b", data))


def check_output_matrix(checker, project_root, output_dir, log_dir, iteration):
    output_dir = resolve(project_root, output_dir)
    log_dir = resolve(project_root, log_dir)
    driver_log = log_dir / "driver.stdout.log"
    checker.check("driver stdout log exists", driver_log.exists(), str(driver_log))
    if driver_log.exists():
        driver_text = driver_log.read_text(encoding="utf-8", errors="replace")
        checker.check("driver stdout log records the extended runner", "run_slam_final_extended.py" in driver_text)
    manifest_path = output_dir / "run_manifest.json"
    checker.check("run manifest exists", manifest_path.exists(), str(manifest_path))
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        checker.check("manifest scenes are chair/drums", manifest.get("scenes") == SCENES, str(manifest.get("scenes")))
        checker.check("manifest seeds are 0/42/123", manifest.get("seeds") == SEEDS, str(manifest.get("seeds")))
        checker.check("manifest variants cover planned matrix", sorted(manifest.get("variants", {})) == sorted(VARIANTS))

    expected = len(SCENES) * len(SEEDS) * len(VARIANTS)
    present_results = list(output_dir.glob("seed_*/*/*/results.json"))
    present_train = list(output_dir.glob("seed_*/*/*/train_stats.json"))
    present_render = list(output_dir.glob("seed_*/*/*/test_render_stats.json"))
    checker.check("results.json count is 48", len(present_results) == expected, str(len(present_results)))
    checker.check("train_stats.json count is 48", len(present_train) == expected, str(len(present_train)))
    checker.check("test_render_stats.json count is 48", len(present_render) == expected, str(len(present_render)))

    all_run_files = True
    all_train_logs = True
    for seed in SEEDS:
        for variant in VARIANTS:
            for scene in SCENES:
                run_dir = output_dir / f"seed_{seed}" / variant / scene
                required = [
                    run_dir / "results.json",
                    run_dir / "per_view.json",
                    run_dir / "train_stats.json",
                    run_dir / "test_render_stats.json",
                    run_dir / "cfg_args",
                    run_dir / "cameras.json",
                ]
                all_run_files = all_run_files and all(path.exists() for path in required)
                train_log = log_dir / f"seed_{seed}" / variant / f"{scene}_train.log"
                if not train_log.exists():
                    all_train_logs = False
                    continue
                first = train_log.read_text(encoding="utf-8", errors="replace").splitlines()[0]
                normalized = first.replace("/", "\\")
                if (
                    "outputs\\slam_final_zhou_extended" not in normalized
                    or f"--iterations {iteration}" not in first
                    or f"--seed {seed}" not in first
                ):
                    all_train_logs = False
    checker.check("every run has required JSON/config files", all_run_files)
    checker.check("each train log first line records output path, iterations, and seed", all_train_logs)


def check_metrics(checker, project_root, result_dir):
    result_dir = resolve(project_root, result_dir)
    raw_csv = result_dir / "zhou_extended_raw.csv"
    summary_csv = result_dir / "zhou_extended_summary.csv"
    primary_csv = result_dir / "zhou_primary_summary.csv"
    edge_csv = result_dir / "zhou_edge_weight_ablation.csv"
    adaptive_csv = result_dir / "zhou_adaptive_threshold_ablation.csv"
    for path in [raw_csv, result_dir / "zhou_extended_raw.json", summary_csv, result_dir / "zhou_extended_summary.json", primary_csv, edge_csv, adaptive_csv]:
        checker.check(f"metric artifact exists: {path.name}", path.exists(), str(path))
    if not raw_csv.exists() or not summary_csv.exists():
        return

    raw_rows = read_csv(raw_csv)
    summary_rows = read_csv(summary_csv)
    checker.check("raw metric row count is 48", len(raw_rows) == 48, str(len(raw_rows)))
    checker.check("raw scenes only chair/drums", sorted({row["scene"] for row in raw_rows}) == SCENES)
    checker.check("raw seeds only 0/42/123", sorted({int(row["seed"]) for row in raw_rows}) == SEEDS)
    checker.check("raw variants cover planned matrix", sorted({row["variant"] for row in raw_rows}) == sorted(VARIANTS))

    primary_rows = [row for row in raw_rows if row["variant"] in PRIMARY_VARIANTS]
    checker.check("primary matrix has 24 raw rows", len(primary_rows) == 24, str(len(primary_rows)))
    checker.check(
        "summary rows have n=3 for all scene/variant pairs",
        all(int(float(row["n"])) == 3 for row in summary_rows) and len(summary_rows) == 16,
        f"rows={len(summary_rows)}",
    )

    if edge_csv.exists():
        edge_rows = read_csv(edge_csv)
        checker.check("edge ablation table covers baseline plus three weights", sorted({row["variant"] for row in edge_rows}) == sorted(EDGE_VARIANTS))
    if adaptive_csv.exists():
        adaptive_rows = read_csv(adaptive_csv)
        checker.check("adaptive ablation table covers baseline plus three thresholds", sorted({row["variant"] for row in adaptive_rows}) == sorted(ADAPTIVE_VARIANTS))

    trace_ok = True
    for row in raw_rows:
        result_path = resolve(project_root, row["results_json"])
        train_path = resolve(project_root, row["train_stats_json"])
        render_path = resolve(project_root, row["test_render_stats_json"])
        if not (result_path.exists() and train_path.exists() and render_path.exists()):
            trace_ok = False
            continue
        metrics = metric_values(load_json(result_path))
        train = load_json(train_path)
        render = load_json(render_path)
        comparisons = [
            (row.get("psnr"), metrics.get("PSNR")),
            (row.get("ssim"), metrics.get("SSIM")),
            (row.get("lpips"), metrics.get("LPIPS")),
            (row.get("train_minutes"), train.get("train_minutes")),
            (row.get("peak_vram_mb"), train.get("peak_vram_mb")),
            (row.get("fps"), render.get("fps")),
            (row.get("num_gaussians"), train.get("num_gaussians")),
            (row.get("filter_updates"), train.get("filter_updates")),
            (row.get("filter_skips"), train.get("filter_skips")),
            (row.get("filter_refresh_calls"), train.get("filter_refresh_calls")),
            (row.get("filter_refresh_seconds"), train.get("filter_refresh_seconds")),
            (row.get("adaptive_checks"), train.get("adaptive_checks")),
            (row.get("adaptive_check_seconds"), train.get("adaptive_check_seconds")),
        ]
        if not all(almost_equal(left, right) for left, right in comparisons):
            trace_ok = False
    checker.check("raw CSV values match per-run JSON artifacts", trace_ok)


def check_report(checker, project_root, report_tex, pdf_path):
    report_tex = resolve(project_root, report_tex)
    pdf_path = resolve(project_root, pdf_path)
    checker.check("final PDF exists", pdf_path.exists(), str(pdf_path))
    checker.check("final PDF filename is strict", pdf_path.name == PDF_NAME, pdf_path.name)
    if pdf_path.exists():
        pages = pdf_page_count(pdf_path)
        checker.check("PDF page count is 8-15", 8 <= pages <= 15, f"pages={pages}")

    checker.check("report source exists", report_tex.exists(), str(report_tex))
    if not report_tex.exists():
        return
    text = report_tex.read_text(encoding="utf-8", errors="replace")
    checker.check("report includes AI Usage Statement", "AI Usage Statement" in text)
    banned_hits = []
    for scene in BANNED_REPORT_SCENES:
        if re.search(rf"\b{re.escape(scene)}\b", text, flags=re.IGNORECASE):
            banned_hits.append(scene)
    checker.check("report source does not contain old scene names", not banned_hits, ",".join(banned_hits))
    figure_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    missing = []
    for fig in figure_paths:
        fig_path = (report_tex.parent / fig).resolve()
        if not fig_path.exists():
            missing.append(str(fig_path))
    checker.check("all report figures exist", not missing, "; ".join(missing[:3]))


def check_package(checker, project_root, package_dir, zip_path, github_link):
    package_dir = resolve(project_root, package_dir)
    zip_path = resolve(project_root, zip_path)
    github_link = resolve(project_root, github_link)
    checker.check("package directory exists", package_dir.exists(), str(package_dir))
    checker.check("ZIP exists", zip_path.exists(), str(zip_path))
    checker.check("ZIP filename is strict", zip_path.name == ZIP_NAME, zip_path.name)
    required_dirs = ["metrics", "logs", "configs", "figures", "renders", "source", "commands", "report"]
    if package_dir.exists():
        for name in required_dirs:
            checker.check(f"package contains {name}/", (package_dir / name).exists())
        for name in ["README_IMPROVEMENT.md", "GitHub_Link_Zhou.txt", PDF_NAME]:
            checker.check(f"package root contains {name}", (package_dir / name).exists())
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            names = set(archive.namelist())
        for name in required_dirs:
            checker.check(f"ZIP contains {name}/", any(item.startswith(f"{name}/") for item in names))
        for name in ["README_IMPROVEMENT.md", "GitHub_Link_Zhou.txt", PDF_NAME]:
            checker.check(f"ZIP root contains {name}", name in names)

    checker.check("GitHub link file exists", github_link.exists(), str(github_link))
    if github_link.exists():
        link_text = github_link.read_text(encoding="utf-8", errors="replace")
        checker.check("GitHub link points to v2 branch", "zhou-chenglong-final-v2" in link_text)
        checker.check("GitHub link includes a commit hash", bool(re.search(r"\b[0-9a-f]{7,40}\b", link_text, flags=re.IGNORECASE)))


def main():
    parser = argparse.ArgumentParser(description="Validate the Zhou v2 SLAM final package and evidence.")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--output_dir", default="outputs/slam_final_zhou_extended")
    parser.add_argument("--log_dir", default="logs/slam_final_zhou_extended")
    parser.add_argument("--result_dir", default="results/zhou_extended")
    parser.add_argument("--report_tex", default="report_zhou/main.tex")
    parser.add_argument("--pdf_path", default=PDF_NAME)
    parser.add_argument("--package_dir", default="submission_data_zhou_v2")
    parser.add_argument("--zip_path", default=ZIP_NAME)
    parser.add_argument("--github_link", default="GitHub_Link_Zhou.txt")
    parser.add_argument("--iteration", type=int, default=30000)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    checker = Checker()
    check_output_matrix(checker, project_root, args.output_dir, args.log_dir, args.iteration)
    check_metrics(checker, project_root, args.result_dir)
    check_report(checker, project_root, args.report_tex, args.pdf_path)
    check_package(checker, project_root, args.package_dir, args.zip_path, args.github_link)

    print()
    if checker.failures:
        print(f"FAILED: {len(checker.failures)} checks failed.")
        return 1
    print("PASS: all Zhou v2 acceptance checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
