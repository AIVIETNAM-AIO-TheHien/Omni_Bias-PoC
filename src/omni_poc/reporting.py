"""Incremental run persistence and provenance-enforced 12-cell comparison reporting."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omni_poc.client import CaseExecutionResult
from omni_poc.config import BaselineConfig, TestCaseSpec

ALLOWED_STATUSES = frozenset({"PASS", "FAIL", "UNSUPPORTED", "NOT TESTED"})


def get_git_revision(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class RunStore:
    """Persists manifest, startup/teardown diagnostics, and incremental per-case results."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "manifest.json"

    def backend_dir(self, backend_name: str) -> Path:
        path = self.run_dir / backend_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def outputs_dir(self, backend_name: str) -> Path:
        path = self.backend_dir(backend_name) / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def cases_dir(self, backend_name: str) -> Path:
        path = self.backend_dir(backend_name) / "cases"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_manifest(self, manifest: dict[str, Any]) -> Path:
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return self.manifest_path

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Run manifest missing (no provenance): {self.manifest_path}")
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_backend_json(self, backend_name: str, filename: str, payload: dict[str, Any]) -> Path:
        path = self.backend_dir(backend_name) / filename
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def save_case_result(self, result: CaseExecutionResult) -> Path:
        """Persist a single case immediately so results survive Colab runtime interruptions."""
        if result.status not in ALLOWED_STATUSES:
            raise ValueError(f"Invalid status {result.status!r}; expected one of {sorted(ALLOWED_STATUSES)}")
        path = self.cases_dir(result.backend) / f"{result.case_id}.json"
        path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


def validate_provenance(manifest: dict[str, Any]) -> None:
    """Refuse to render an experimental table if mandatory provenance fields are absent."""
    required_top = ("run_id", "created_at_utc", "git_sha", "model", "hardware", "fixture_checks")
    missing = [key for key in required_top if key not in manifest or manifest[key] in (None, "")]
    if missing:
        raise ValueError(f"Cannot generate comparison report without provenance fields: {missing}")

    model = manifest["model"]
    if not isinstance(model, dict) or not model.get("repo_id") or not model.get("revision"):
        raise ValueError("Provenance manifest missing model.repo_id or model.revision")


def build_comparison_report(
    run_dir: Path,
    config: BaselineConfig,
    cases: list[TestCaseSpec],
) -> dict[str, Any]:
    """Assemble the 12-cell comparison table strictly from persisted run artifacts."""
    store = RunStore(run_dir)
    manifest = store.read_manifest()
    validate_provenance(manifest)

    backend_summaries: dict[str, dict[str, Any]] = {}
    for backend_name in ("core", "omni"):
        b_dir = run_dir / backend_name
        startup_path = b_dir / "startup.json"
        warmup_path = b_dir / "warmup.json"
        teardown_path = b_dir / "teardown.json"
        backend_summaries[backend_name] = {
            "label": config.backends[backend_name].label,
            "startup": json.loads(startup_path.read_text(encoding="utf-8")) if startup_path.is_file() else None,
            "warmup": json.loads(warmup_path.read_text(encoding="utf-8")) if warmup_path.is_file() else None,
            "teardown": json.loads(teardown_path.read_text(encoding="utf-8")) if teardown_path.is_file() else None,
        }

    rows: list[dict[str, Any]] = []
    for case in cases:
        cells: dict[str, dict[str, Any]] = {}
        for backend_name in ("core", "omni"):
            case_file = run_dir / backend_name / "cases" / f"{case.id}.json"
            if case_file.is_file():
                record = json.loads(case_file.read_text(encoding="utf-8"))
                if record.get("status") not in ALLOWED_STATUSES:
                    raise ValueError(f"Invalid status in {case_file}: {record.get('status')}")
                cells[backend_name] = record
            else:
                b_spec = case.backends[backend_name]
                if not b_spec.supported:
                    cells[backend_name] = {
                        "case_id": case.id,
                        "case_name": case.name,
                        "backend": backend_name,
                        "status": "UNSUPPORTED",
                        "request_sent": False,
                        "reason": b_spec.unsupported_reason,
                        "citation": b_spec.unsupported_citation,
                    }
                else:
                    cells[backend_name] = {
                        "case_id": case.id,
                        "case_name": case.name,
                        "backend": backend_name,
                        "status": "NOT TESTED",
                        "request_sent": False,
                        "reason": "No persisted case artifact found for this run.",
                    }

        rows.append(
            {
                "case_id": case.id,
                "case_name": case.name,
                "input_modalities": list(case.input_modalities),
                "required_output_modalities": list(case.required_output_modalities),
                "core": cells["core"],
                "omni": cells["omni"],
            }
        )

    report = {
        "schema_version": config.experiment.schema_version,
        "run_id": manifest["run_id"],
        "created_at_utc": manifest["created_at_utc"],
        "git_sha": manifest["git_sha"],
        "model": manifest["model"],
        "installed_versions": manifest.get("installed_versions", {}),
        "hardware": manifest["hardware"],
        "hardware_gate": manifest.get("hardware_gate"),
        "weight_download_s": manifest.get("weight_download_s"),
        "vram_sample_interval_s": config.runtime.vram_sample_interval_s,
        "backends": backend_summaries,
        "matrix": rows,
    }
    return report


def _format_cell(cell: dict[str, Any]) -> str:
    status = cell.get("status", "NOT TESTED")
    parts = [f"**{status}**"]
    latency = cell.get("latency_s")
    if latency is not None:
        parts.append(f"{latency:.2f}s")
    vram = cell.get("vram_summary") or {}
    peak = vram.get("peak_used_mib")
    if peak is not None:
        parts.append(f"peak {peak} MiB")
    corr = cell.get("correctness") or {}
    corr_label = corr.get("label")
    if corr_label and corr_label != "N/A" and status == "PASS":
        parts.append(f"fact: {corr_label}")
    if status in ("UNSUPPORTED", "NOT TESTED", "FAIL") and cell.get("reason"):
        short_reason = str(cell["reason"]).replace("\n", " ")
        if len(short_reason) > 90:
            short_reason = short_reason[:87] + "..."
        parts.append(short_reason)
    return " · ".join(parts)


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render the provenance-backed 12-cell comparison table and backend diagnostics to Markdown."""
    hw = report["hardware"]
    gpus = hw.get("gpus") or []
    gpu_desc = (
        f"{gpus[0]['name']} ({gpus[0]['memory_total_mib']} MiB, driver {gpus[0]['driver_version']})"
        if gpus
        else f"None ({hw.get('nvidia_smi_error') or 'no GPU'})"
    )
    gate = report.get("hardware_gate") or {}
    lines = [
        f"# Mini PoC Run Report — `{report['run_id']}`",
        "",
        "## Provenance",
        "",
        f"- **Created (UTC):** `{report['created_at_utc']}`",
        f"- **Git SHA:** `{report['git_sha']}`",
        f"- **Model:** `{report['model']['repo_id']}` @ `{report['model']['revision']}`",
        f"- **OS / Python:** `{hw['os_name']} {hw['os_release']}` / Python `{hw['python_version']}`",
        f"- **GPU:** `{gpu_desc}`",
        f"- **RAM / Free Disk:** `{hw['ram_total_gb']} GiB` RAM / `{hw['disk_free_gb']} GiB` free disk",
        f"- **L4 Hardware Gate:** `{'ELIGIBLE' if gate.get('eligible') else 'BLOCKED'}`",
        f"- **Weight Download Time:** `{report['weight_download_s']} s`"
        if report.get("weight_download_s") is not None
        else "- **Weight Download Time:** `not run`",
        f"- **VRAM Sampling Interval:** `{report['vram_sample_interval_s']} s`",
        "",
    ]

    if gate.get("reasons"):
        lines.append("> [!WARNING]")
        lines.append("> Hardware gate blocked GPU execution:")
        for reason in gate["reasons"]:
            lines.append(f"> - {reason}")
        lines.append("")

    lines.extend(
        [
            "## Backend Startup & Teardown",
            "",
            "| Backend | Startup Status | Launch→Ready (s) | Weight Load (s) | Baseline→Peak Startup VRAM (MiB) | OOM / Failed Stage | VRAM Released |",
            "|---|---|---:|---:|---|---|---|",
        ]
    )

    for backend_name in ("core", "omni"):
        b_info = report["backends"][backend_name]
        startup = b_info.get("startup")
        teardown = b_info.get("teardown")
        if startup is None:
            lines.append(f"| {b_info['label']} | `NOT RUN` | — | — | — | — | — |")
            continue
        vram = startup.get("vram_summary") or {}
        vram_str = (
            f"{vram.get('baseline_mib')} → {vram.get('peak_used_mib')}"
            if vram.get("peak_used_mib") is not None
            else "—"
        )
        diag = startup.get("diagnostics") or {}
        oom_str = (
            f"OOM ({diag.get('failed_stage') or 'unknown'})"
            if diag.get("oom_detected")
            else (diag.get("failed_stage") or "None")
        )
        wl = diag.get("weight_load_seconds")
        wl_str = f"{wl:.2f}" if isinstance(wl, (int, float)) else "—"
        rel = (teardown or {}).get("vram_release") or {}
        rel_str = "yes" if rel.get("released") is True else ("no" if rel.get("released") is False else "—")
        lines.append(
            f"| {b_info['label']} | `{startup['status']}` | {startup['launch_to_ready_s']:.2f} | "
            f"{wl_str} | {vram_str} | {oom_str} | {rel_str} |"
        )

    for backend_name in ("core", "omni"):
        startup = report["backends"][backend_name].get("startup") or {}
        if startup.get("status") != "FAIL":
            continue
        label = report["backends"][backend_name]["label"]
        diag = startup.get("diagnostics") or {}
        lines.extend(["", f"### {label} startup failure", ""])
        if startup.get("error"):
            lines.extend(f"    {line}" for line in startup["error"].splitlines())
            lines.append("")
        primary_error = diag.get("primary_error_line")
        if not primary_error:
            matched_errors = diag.get("matched_error_lines") or []
            primary_error = matched_errors[-1] if matched_errors else None
        if primary_error:
            lines.extend(f"    {line}" for line in primary_error.splitlines())
            lines.append("")
        else:
            lines.extend(["No specific error was found in the captured startup log.", ""])
        lines.append(f"Full backend output: `{backend_name}/server.log`.")

    lines.extend(
        [
            "",
            "## 12-Cell Modality Comparison Matrix",
            "",
            "| Case | Input → Required Output | vLLM Core (`0.32.0`) | vLLM-Omni (`0.32.0`) |",
            "|---|---|---|---|",
        ]
    )
    for row in report["matrix"]:
        io_label = f"{' + '.join(row['input_modalities'])} → {' + '.join(row['required_output_modalities'])}"
        lines.append(
            f"| `{row['case_id']}` ({row['case_name']}) | {io_label} | "
            f"{_format_cell(row['core'])} | {_format_cell(row['omni'])} |"
        )

    lines.extend(
        [
            "",
            "## Scoring Notes",
            "",
            "- `PASS` means real inference returned every required modality (non-empty text; decodable non-silent WAV for speech, pending human listening verification).",
            "- Factual accuracy against fixture ground truth (`fact: MATCH / PARTIAL / MISMATCH / NEEDS_LISTENING`) is tracked separately from `PASS`/`FAIL`.",
            "- `UNSUPPORTED` cites the exact backend, checkpoint, and version scope.",
            "- `NOT TESTED` indicates no inference request was sent, together with the explicit reason.",
            "",
        ]
    )
    return "\n".join(lines)


def export_comparison_artifacts(
    run_dir: Path,
    config: BaselineConfig,
    cases: list[TestCaseSpec],
) -> tuple[Path, Path, dict[str, Any]]:
    report = build_comparison_report(run_dir, config, cases)
    json_path = run_dir / "comparison_table.json"
    md_path = run_dir / "comparison_table.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_comparison_markdown(report), encoding="utf-8")
    return json_path, md_path, report
