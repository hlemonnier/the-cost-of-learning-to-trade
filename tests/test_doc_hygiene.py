"""Repository hygiene: Markdown links, leak/AI-residue guard, bloat limits, and packaging checks."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import re
import statistics
import subprocess
import tomllib
import unittest
from urllib.parse import unquote


REPO_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = frozenset({
    ".md", ".py", ".json", ".toml", ".tex", ".typ", ".txt", ".csv", ".tsv", ".yml", ".yaml", ".cff", ".svg",
})
TEXT_NAMES = frozenset({"LICENSE", ".gitignore"})
MAX_TRACKED_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB per tracked file
MAX_REPORT_PDF_BYTES = 1_800_000  # < 1.8 MB publication PDF cap (strictly under 2 MiB limit)

# Built dynamically so this test file itself is scanned with zero exemptions.
FORBIDDEN_PATTERNS = (
    ("internal_issue_id", re.compile(r"\b(?:P" + r"ER|A" + r"UD)-\d+\b")),
    ("private_tracker_ref", re.compile(r"\bLin" + r"ear\s+issues?\b", re.IGNORECASE)),
    ("dead_original_tag", re.compile(r"audit/orig" + r"inal-c9d1d4c")),
    ("dead_reviewed_tag", re.compile(r"audit/revi" + r"ewed-1174293")),
    ("dead_commit_0620", re.compile(r"\b0620" + r"e68\b")),
    ("dead_commit_8db6", re.compile(r"\b8db6" + r"208\b")),
    ("dead_commit_ac7b", re.compile(r"\bac7b" + r"70b\b")),
    ("chatgpt_citation_token", re.compile(r":chat" + r"gpt-content-reference", re.IGNORECASE)),
    ("chatgpt_ref", re.compile(r"\bChat" + r"GPT\b", re.IGNORECASE)),
    ("gpt6_ref", re.compile(r"\bGPT-" + r"6\b", re.IGNORECASE)),
    ("codex_ref", re.compile(r"\bCo" + r"dex\b", re.IGNORECASE)),
    ("astra_agent_ref", re.compile(r"\bAst" + r"ra\b")),
    ("sol_agent_ref", re.compile(r"\bS" + r"ol\s+agents?\b", re.IGNORECASE)),
    ("primary_agent_ref", re.compile(r"\bprimary[- ]ag" + r"ent\b", re.IGNORECASE)),
    ("original_email_ref", re.compile(r"\boriginal\s+em" + r"ail\b", re.IGNORECASE)),
    ("task_statement_ref", re.compile(r"Trade\s+Learning_Pa" + r"rt_\d", re.IGNORECASE)),
    ("agents_md_ref", re.compile(r"\bAGE" + r"NTS\.md\b")),
)

FORBIDDEN_SUFFIXES = (".npy", ".npz", ".csv.gz", ".log", ".pyc", ".pyo", ".DS_Store")
FORBIDDEN_PATH_PARTS = frozenset({".venv", "__pycache__", ".pytest_cache", ".ruff_cache"})
FORBIDDEN_PREFIXES = (
    "tmp/",
    "data/",
    "output/",
    "outputs/reproduction/",
    "outputs/control_cache/",
    "outputs/verification/",
    "outputs/reference/",
    "outputs/publication/",
    "extensions/",
)
ROOT_INSTRUCTIONS = "AGE" + "NTS.md"
FORBIDDEN_TRACKED_FILES = frozenset({
    "WORK" + "LOG.md",
    "DESIGN.md",
    "EVIDENCE.md",
    "BENCHMARK.md",
    "ruff.toml",
    "docs/publication-manifest.json",
})


def _git_tracked_files() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO_ROOT)
    return raw.decode("utf-8").split("\0")[:-1]


def _paper_payload() -> dict[str, dict]:
    builder_path = REPO_ROOT / "report" / "build_pdf.py"
    spec = importlib.util.spec_from_file_location("report_build_pdf", builder_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_payload()


class TestRepositoryDocHygiene(unittest.TestCase):
    def test_all_tracked_markdown_relative_links_resolve(self):
        broken = []
        for rel in _git_tracked_files():
            path = REPO_ROOT / rel
            if path.suffix != ".md":
                continue
            plain = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
            targets = re.findall(r"\[[^\]]*\]\(([^\n)]+)\)", plain)
            targets += re.findall(r'(?:href|src)="([^"]+)"', plain)
            for raw_target in targets:
                target = raw_target.strip().split(' "')[0].strip("<>")
                if target.startswith(("#", "http:", "https:", "mailto:")):
                    continue
                resolved = unquote(target.split("#", 1)[0])
                if resolved and not (path.parent / resolved).exists():
                    broken.append(f"{rel} -> {resolved}")
        self.assertEqual(broken, [], f"Broken relative Markdown links: {broken}")

    def test_no_leaked_private_metadata_or_agent_residue(self):
        leaks = []
        for rel in _git_tracked_files():
            path = REPO_ROOT / rel
            if not (path.suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES):
                continue
            content = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in FORBIDDEN_PATTERNS:
                # Allow the root filename only. Scan its contents like any other file.
                if (rel != ROOT_INSTRUCTIONS and pattern.search(rel)) or pattern.search(content):
                    leaks.append(f"{rel} ({label})")
        self.assertEqual(leaks, [], f"Leaked private metadata or agent residue in tracked files: {leaks}")

    def test_no_tracked_caches_bloat_or_harness_files(self):
        violations = []
        oversized = []
        for rel in _git_tracked_files():
            parts = Path(rel).parts
            if (
                rel in FORBIDDEN_TRACKED_FILES
                or rel.endswith(FORBIDDEN_SUFFIXES)
                or ".part-" in rel
                or rel.endswith("_failure_modes.md")
                or any(part in FORBIDDEN_PATH_PARTS or part.startswith(".venv-") for part in parts)
                or rel.startswith(FORBIDDEN_PREFIXES)
            ):
                violations.append(rel)
            size = (REPO_ROOT / rel).stat().st_size
            if size > MAX_TRACKED_FILE_BYTES:
                oversized.append(f"{rel} ({size / 1024 / 1024:.2f} MiB)")
        self.assertEqual(violations, [], f"Forbidden regenerable, harness, or archive files tracked in Git: {violations}")
        self.assertEqual(oversized, [], f"Tracked files exceeding {MAX_TRACKED_FILE_BYTES // (1024 * 1024)} MiB: {oversized}")

    def test_public_license_and_packaging_hygiene(self):
        license_path = REPO_ROOT / "LICENSE"
        self.assertTrue(license_path.is_file())
        self.assertIn("MIT License", license_path.read_text(encoding="utf-8"))
        self.assertTrue((REPO_ROOT / "CITATION.cff").is_file())
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["license"], "MIT")
        self.assertEqual(pyproject["project"]["license-files"], ["LICENSE"])
        ruff_lint = pyproject["tool"]["ruff"]["lint"]
        self.assertEqual(ruff_lint["select"], ["E", "F"])
        self.assertFalse(ruff_lint.get("per-file-ignores"), "Ruff per-file E/F suppressions are forbidden")

    def test_report_consolidation_pdf_and_builder_payload(self):
        tracked_report = sorted(
            rel for rel in _git_tracked_files() if rel.startswith("report/")
        )
        expected_report = [
            "report/Cost_of_Learning_to_Trade.pdf",
            "report/RESEARCH_REPORT.md",
            "report/build_pdf.py",
            "report/paper.typ",
        ]
        self.assertEqual(
            tracked_report,
            expected_report,
            f"Unexpected or missing files in consolidated report/: {tracked_report}",
        )

        pdf_path = REPO_ROOT / "report" / "Cost_of_Learning_to_Trade.pdf"
        self.assertTrue(pdf_path.is_file())
        pdf_head = pdf_path.read_bytes()[:5]
        self.assertEqual(pdf_head, b"%PDF-", "Compiled report is not a valid PDF")
        pdf_size = pdf_path.stat().st_size
        self.assertLessEqual(
            pdf_size,
            MAX_REPORT_PDF_BYTES,
            f"Report PDF ({pdf_size:,d} bytes) exceeds {MAX_REPORT_PDF_BYTES:,d}-byte cap",
        )

        payload = _paper_payload()
        self.assertEqual(
            set(payload.keys()),
            {"core", "bayes", "market", "cpp", "alpha", "frontier"},
        )
        self.assertEqual(len(payload["core"]["bounds_rows"]), 9)
        self.assertGreaterEqual(len(payload["market"]["oos_rows"]), 6)
        self.assertGreaterEqual(payload["bayes"]["n_regimes_total"], 20)
        self.assertEqual(payload["frontier"]["n_cells"], 240)
        self.assertEqual(payload["alpha"]["n_holdout_days"], 32)
        self.assertEqual(payload["alpha"]["n_oos_days"], 32)



def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _csv_rows(rel: str) -> list[dict[str, str]]:
    with (REPO_ROOT / rel).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestProseMatchesCuratedEvidence(unittest.TestCase):
    """Recompute prose claims from results/ instead of trusting transcription."""

    report = "report/RESEARCH_REPORT.md"
    paper = "report/paper.typ"

    def test_phase_boundary_table_matches_csv(self):
        source = {row["name"]: row for row in _csv_rows("results/bayes_adaptive/phase_boundary.csv")}
        columns = ("U0", "V_BA", "V_WQ_eval", "BA_minus_WQ", "BA_minus_FM", "FM_minus_WQ")
        checked = 0
        for line in _read(self.report).splitlines():
            cells = [cell.strip().strip("*`") for cell in line.strip().strip("|").split("|")]
            if len(cells) != 11 or cells[0] not in source:
                continue
            row = source[cells[0]]
            for text, column in zip(cells[4:10], columns):
                self.assertAlmostEqual(
                    float(text), float(row[column]), delta=5.001e-6, msg=f"{cells[0]} {column}",
                )
            recovered = float(cells[10].rstrip("%"))
            self.assertAlmostEqual(recovered, float(row["pct_uncertainty_recovered"]), delta=0.05001)
            checked += 1
        self.assertGreaterEqual(checked, 13)

    def test_tightness_range_compares_the_bound_with_its_own_model(self):
        rows = json.loads(_read("results/core_benchmarks.json"))["theory_switching_bounds"]
        published = sorted({row["theta"] for row in rows})
        benchmark = json.loads(_read("configs/protocol.json"))["theta_grid"]
        self.assertNotEqual(published, benchmark, "Published cells now cover the benchmark grid")
        grid = ", ".join(f"{theta:.2f}" for theta in published)
        ratios = [100.0 * row["reset_model_tightness_ratio"] for row in rows]
        claim = f"{min(ratios):.1f}%–{max(ratios):.1f}%"
        full_model = [100.0 * row["tightness_ratio"] for row in rows]
        superseded = f"{min(full_model):.1f}%–{max(full_model):.1f}%"
        for rel, count in (("README.md", 2), ("docs/mathematical_appendix.md", 1), (self.report, 2)):
            text = _read(rel)
            self.assertNotIn(superseded, text, f"{rel}: range still divides by full-model regret")
            lines = [line for line in text.splitlines() if claim in line]
            self.assertEqual(len(lines), count, f"{rel}: expected {count} statements of {claim}")
            for line in lines:
                self.assertIn(grid, line, f"{rel}: tightness range without its theta grid")
                self.assertRegex(line, r"reset(?: switching)?[- ]model", f"{rel}: tightness range without its model")
        core = _paper_payload()["core"]
        self.assertEqual(core["bounds_theta"], grid)
        self.assertEqual(f"{core['tight_min']}–{core['tight_max']}", claim)
        paper_claims = [line for line in _read(self.paper).splitlines() if "#core.tight_min" in line]
        self.assertGreaterEqual(len(paper_claims), 2)
        for line in paper_claims:
            self.assertIn("#core.bounds_theta", line)
            self.assertRegex(line, r"reset(?: switching)?[- ]model")
            self.assertNotRegex(line, r"#core\.tight_max\* of (the )?full")

    def test_switching_bound_table_matches_evidence(self):
        rows = json.loads(_read("results/core_benchmarks.json"))["theory_switching_bounds"]
        source = {(f"{row['theta']:.2f}", f"{row['kappa']:.3f}"): row for row in rows}
        columns = (
            "tracking_lower_bound", "tradeoff_lower_bound", "regret_lower_bound", "reset_model_dp_regret",
        )
        checked = set()
        for line in _read(self.report).splitlines():
            cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
            if len(cells) != 7 or tuple(cells[:2]) not in source:
                continue
            row = source[tuple(cells[:2])]
            for text, column in zip(cells[2:6], columns):
                self.assertAlmostEqual(float(text), row[column], delta=6e-5, msg=f"{cells[:2]} {column}")
            self.assertEqual(cells[5], f"{row['reset_model_dp_regret']:.4f}", cells[:2])
            self.assertEqual(cells[6], f"{100.0 * row['reset_model_tightness_ratio']:.1f}%", cells[:2])
            checked.add(tuple(cells[:2]))
        self.assertEqual(checked, set(source))
        paper = {(row["theta"], row["kappa"]): row for row in _paper_payload()["core"]["bounds_rows"]}
        for cell, row in source.items():
            ratio = 100.0 * row["regret_lower_bound"] / row["reset_model_dp_regret"]
            self.assertEqual(paper[cell]["tight"], f"{ratio:.1f}%", cell)

    def test_frontier_monotonicity_claim_matches_cells(self):
        cells = json.loads(_read("results/market/breakeven_frontier.json"))["cells"]
        edge = {
            (c["strategy"], c["fill_model"], c["latency_ms"], c["maker_fee_bps"]): c["net_pnl_bps_notional"]
            for c in cells
        }
        latencies = sorted({key[2] for key in edge})
        fees = sorted({key[3] for key in edge})
        books = sorted({key[:2] for key in edge})
        for book in books:
            for latency in latencies:
                series = [edge[(*book, latency, fee)] for fee in fees]
                self.assertTrue(all(b < a for a, b in zip(series, series[1:])))
        rising = sum(
            any(b >= a for a, b in zip(series, series[1:]))
            for book in books
            for series in [[edge[(*book, latency, 0.0)] for latency in latencies]]
        )
        self.assertGreater(rising, 0, "Latency series are now monotonic. Restore the stronger claim")
        self.assertNotIn("strictly monotonic frontier cells", _read(self.report))
        self.assertNotIn("strictly monotonic cells", _read(self.paper))

    def test_regime_detection_coverage_is_not_claimed(self):
        """No result measures what share of toxic regimes public order flow reveals."""
        claim = re.compile(r"\d+\s*%\s+of\s+toxic|virtually the entire regime", re.IGNORECASE)
        for rel in _git_tracked_files():
            if rel.endswith((".md", ".typ")):
                self.assertNotRegex(_read(rel), claim, f"{rel}: unsupported coverage claim")

    def test_market_tables_and_claims_match_evidence(self):
        """Every ladder row and headline market claim must follow results/."""
        week = json.loads(_read("results/market/summary.json"))
        study = json.loads(_read("results/market/multi_regime_summary.json"))
        holdout = study["holdout"]

        def by_strategy(rows):
            return {row["strategy"]: row for row in rows}

        def contrast(rows, pair, scope=None):
            return next(
                row for row in rows
                if (row["strategy_a"][:2], row["strategy_b"][:2]) == pair
                and (scope is None or row["scope"] == scope)
            )

        periods = {
            "oos": (by_strategy(study["portfolio_oos_conservative"]), by_strategy(study["portfolio_oos_optimistic"])),
            "holdout": tuple(by_strategy(holdout[k]["portfolio"]) for k in ("conservative", "optimistic")),
        }
        report, readme = (_read(rel).replace("**", "") for rel in (self.report, "README.md"))
        for back, front in periods.values():
            for name in ("B3_AdaptiveEWMA_CJ", *(n for n in back if n.startswith("M"))):
                b, f = back[name], front[name]
                self.assertIn(
                    f"| `{name}` | {b['mean_net_pnl_bps_day']:.2f} | {b['hac_se_bps_day']:.2f} "
                    f"| {b['max_drawdown_bps']:,.1f} | {b['net_pnl_bps_notional']:.3f} "
                    f"| {f['mean_net_pnl_bps_day']:+.2f} | {f['hac_se_bps_day']:.2f} "
                    f"| {f['net_pnl_bps_notional']:+.3f} | {f['markout_bps_notional']:+.3f} |",
                    report,
                )
        (oos_back, oos_front), (hold_back, hold_front) = periods["oos"], periods["holdout"]
        for name in oos_back:
            if name[:2] in ("B0", "B1", "B2"):
                continue
            self.assertIn(
                f"| `{name}` | {oos_back[name]['mean_net_pnl_bps_day']:.2f} "
                f"| {oos_front[name]['mean_net_pnl_bps_day']:+.2f} "
                f"| {oos_front[name]['net_pnl_bps_notional']:+.3f} "
                f"| {hold_back[name]['mean_net_pnl_bps_day']:.2f} "
                f"| {hold_front[name]['mean_net_pnl_bps_day']:+.2f} "
                f"| {hold_front[name]['hac_se_bps_day']:.2f} "
                f"| {hold_front[name]['net_pnl_bps_notional']:+.3f} |",
                readme,
            )

        for row in study["turnover_edge_splits"]:
            pair = (row["strategy_a"][:2], row["strategy_b"][:2])
            queue = {"portfolio_all_conservative": "Back", "portfolio_all_optimistic": "Front"}.get(row["scope"])
            if queue is None or pair not in {("M1", "B3"), ("M2", "M1"), ("M3", "M1"), ("M4", "M3"), ("M5", "M4")}:
                continue
            paired = contrast(study["paired_contrasts"], pair, row["scope"])
            self.assertIn(
                f"| `{pair[0]} − {pair[1]}` | {queue} | {paired['mean_diff_bps_day']:+.2f} "
                f"| {paired['t_stat_hac']:+.2f} | {row['turnover_effect_bps_day']:+.2f} "
                f"| {row['edge_effect_bps_day']:+.2f} |",
                report,
            )

        m5 = hold_front["M5_FillEdge"]
        interval = f"[{m5['ci95_low_bps_day']:+.2f}, {m5['ci95_high_bps_day']:+.2f}]"
        lead = contrast(holdout["optimistic"]["paired_contrasts"], ("M5", "M4"))
        private = contrast(holdout["conservative"]["paired_contrasts"], ("M2", "M1"))
        private_week = contrast(week["paired_contrasts"], ("M2", "M1"), "portfolio_oos_conservative")
        private_oos = contrast(study["paired_contrasts"], ("M2", "M1"), "portfolio_all_conservative")
        for text in (report, readme):
            self.assertIn(f"`{m5['mean_net_pnl_bps_day']:+.2f} bps/day`", text)
            self.assertIn(interval, text)
        for claim in (
            f"by `{lead['mean_diff_bps_day']:+.2f}` ($t = {lead['t_stat_hac']:+.2f}$)",
            f"`{private['mean_diff_bps_day']:+.2f} bps/day` ($p = {private['p_value_two_sided']:.3f}$)",
            f"`{private_week['mean_diff_bps_day']:+.2f} [{private_week['ci95_low_bps_day']:+.2f}, "
            f"{private_week['ci95_high_bps_day']:+.2f}] bps/day` ($p = {private_week['p_value_two_sided']:.3f}$)",
            f"`{private_oos['mean_diff_bps_day']:+.2f} bps/day` ($t = {private_oos['t_stat_hac']:+.2f}",
        ):
            self.assertIn(claim, report)

        for back, _ in periods.values():
            for name, row in back.items():
                self.assertLess(row["mean_net_pnl_bps_day"], 0.0, f"{name} now gains from the back of the queue")
        self.assertGreater(m5["ci95_low_bps_day"], 0.0)
        self.assertLess(hold_front["M4_AsymSkewLeadLagHMM_CJ"]["mean_net_pnl_bps_day"], 0.0)

    def test_frontier_counts_match_cells(self):
        frontier = json.loads(_read("results/market/breakeven_frontier.json"))["cells"]
        positive = [c for c in frontier if c["net_pnl_bps_notional"] > 0.0]
        free = {(c["strategy"], c["fill_model"]) for c in positive if c["maker_fee_bps"] == 0.0}
        self.assertEqual(free, {("M5_FillEdge", "optimistic")})
        for rel in (self.report, "README.md"):
            self.assertIn(f"`{len(positive)}/{len(frontier)}`", _read(rel))

    def test_exploration_and_simulation_claims_match_evidence(self):
        cells = json.loads(_read("results/exploration_map.json"))["cells"]
        gain = {(c["flow"], c["theta"], c["kappa"]): c["gain_vs_noinfo"] for c in cells}
        worse = {cell for cell, row in gain.items() if row["belief_ucb"] < 0.0}
        self.assertTrue(all(cell in worse for cell in gain if cell[1] == 0.15 or cell[2] == 0.10))
        for rel in (self.report, "README.md"):
            self.assertIn(f"in {len(worse)} of {len(gain)} settings", _read(rel))
        ratio = gain["symmetric", 0.65, 0.002]["active"] / gain["benign_toxic", 0.65, 0.002]["active"]
        report = _read(self.report).replace("**", "")
        self.assertIn(f"exact values give {ratio:.1f}×", report)
        for (flow, theta, kappa), row in gain.items():
            if theta >= 0.35:
                label = "Symmetric" if flow == "symmetric" else "Benign–toxic"
                self.assertIn(
                    f"| {label} | `({theta}, {kappa})` | {row['active']:+.3f} "
                    f"| {row['belief_ucb']:+.3f} | {row['voi1']:+.3f} |",
                    report,
                )
        for row in json.loads(_read("results/bayes_adaptive/phase_boundary_monte_carlo.json")):
            low, high = row["simulated_ci95"]
            self.assertIn(f"`{row['simulated_gain']:+.4f}` `[{low:+.4f}, {high:+.4f}]`", report)
            self.assertIn(f"`{row['simulated_gain']:+.4f}`", _read("README.md"))

    def test_daily_dispersion_claims(self):
        daily: dict[str, dict[str, list[float]]] = {}
        for row in _csv_rows("results/market/oos_daily_conservative.csv"):
            by_date = daily.setdefault(row["strategy"], {})
            by_date.setdefault(row["date"], []).append(float(row["net_pnl_bps_day"]))
        std = {
            name: statistics.stdev(statistics.fmean(values) for values in by_date.values())
            for name, by_date in daily.items()
        }
        b3, m1 = std["B3_AdaptiveEWMA_CJ"], std["M1_PublicHMM_CJ"]
        self.assertIn(
            f"standard deviation **{b3 / m1:.1f}×** (`{b3:.2f} -> {m1:.2f} bps/day`)", _read(self.report),
        )
        payload = _paper_payload()["market"]
        self.assertEqual(
            [payload[key] for key in ("std_ratio", "b3_std", "m1_std")],
            [f"{b3 / m1:.1f}×", f"{b3:.2f}", f"{m1:.2f}"],
        )
        self.assertIn(
            "standard deviation *#mkt.std_ratio* (#mkt.b3_std $->$ #mkt.m1_std bps/day)", _read(self.paper),
        )

    def test_benchmark_table_matches_evidence(self):
        day = json.loads(_read("results/market/cpp_benchmark.json"))["binance_l1_day"]
        summary = day["summary"]
        self.assertEqual(summary["max_py_vs_cpp_diff"], 0.0)
        report = _read(self.report).replace("**", "")
        full, fast = summary["overall_ladder_speedup_x"], summary["overall_ladder_fast_speedup_x"]
        self.assertIn(
            f"| `B0..M2` ladder | {summary['total_ladder_python_ms']:,.1f} "
            f"| {summary['total_ladder_cpp_ms']:,.1f} | {summary['total_ladder_cpp_fast_ms']:,.1f} "
            f"| {full:.1f}× / {fast:.1f}× |",
            report,
        )
        self.assertIn(f"{full:.1f}×–{fast:.1f}×", _read("README.md"))


if __name__ == "__main__":
    unittest.main()
