"""Repository hygiene: Markdown links, leak/AI-residue guard, bloat limits, and packaging checks."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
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

# Only the root instructions may name this file and the tools they configure.
ROOT_INSTRUCTIONS = "AGE" + "NTS.md"
ROOT_INSTRUCTION_REFS = frozenset({"agents_md_ref", "gpt6_ref", "codex_ref", "astra_agent_ref"})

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
                if rel == ROOT_INSTRUCTIONS and label in ROOT_INSTRUCTION_REFS:
                    continue
                if pattern.search(rel) or pattern.search(content):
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
        self.assertEqual(pyproject["project"]["license"], {"file": "LICENSE"})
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

        builder_path = REPO_ROOT / "report" / "build_pdf.py"
        spec = importlib.util.spec_from_file_location("report_build_pdf", builder_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        payload = module.build_payload()
        self.assertEqual(
            set(payload.keys()),
            {"core", "bayes", "market", "cpp", "alpha", "frontier"},
        )
        self.assertEqual(len(payload["core"]["bounds_rows"]), 9)
        self.assertGreaterEqual(len(payload["market"]["oos_rows"]), 6)
        self.assertGreaterEqual(payload["bayes"]["n_regimes_total"], 20)
        self.assertEqual(payload["frontier"]["n_cells"], 192)
        self.assertEqual(payload["alpha"]["n_oos_days"], 32)


if __name__ == "__main__":
    unittest.main()
