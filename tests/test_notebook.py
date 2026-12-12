"""Validate notebooks/mini_poc_colab.ipynb structure and execute all CPU-safe cells."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import nbclient
import nbformat

from omni_poc.config import load_baseline_config

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "mini_poc_colab.ipynb"


def test_colab_notebook_is_valid_nbformat():
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) >= 8
    tags = {tag for cell in nb.cells for tag in cell.metadata.get("tags", [])}
    assert "cpu_safe" in tags
    assert "gpu_l4" in tags


def test_colab_reused_backend_env_repairs_ninja_and_launches_fresh_runner(work_dir, monkeypatch, capsys):
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    cells = {cell["id"]: cell["source"] for cell in notebook.cells}
    env_dirs = {name: work_dir / "envs" / f"vllm-{name}" for name in ("core", "omni")}
    for env_dir in env_dirs.values():
        bin_dir = env_dir / "bin"
        bin_dir.mkdir(parents=True)
        for name in ("python", "vllm"):
            exe = bin_dir / name
            exe.touch()
            exe.chmod(0o755)

    report_path = work_dir / "comparison_table.json"
    report = {
        "backends": {
            "omni": {"startup": {
                "status": "FAIL",
                "error": "Server process exited prematurely with code 1",
                "diagnostics": {"primary_error_line": "FileNotFoundError: No such file or directory: 'ninja'"},
                "log_path": str(work_dir / "omni" / "server.log"),
            }},
        },
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    install_cmds = []
    ninja_checks = []
    cli_calls = []

    def colab_path(value):
        path_text = str(value)
        if path_text.startswith("/content/"):
            return work_dir / path_text.removeprefix("/content/")
        return Path(value)

    def which(name, path=None):
        if name == "uv":
            return "uv"
        ninja = Path(path.split(os.pathsep)[0]) / name
        return str(ninja) if ninja.is_file() else None

    def run(command, **kwargs):
        if command[:3] == ["uv", "pip", "install"]:
            install_cmds.append(command)
            ninja = Path(command[command.index("--python") + 1]).with_name("ninja")
            ninja.touch()
            ninja.chmod(0o755)
        else:
            assert command[:4] == [sys.executable, "-m", "pip", "install"]

    def check_output(command, **kwargs):
        if command == ["ninja", "--version"]:
            ninja_checks.append(which("ninja", kwargs["env"]["PATH"]))
            assert kwargs["env"]["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
            return "1.13.0\n"
        if command[1] == "-c":
            if "sys.version" in command[2]:
                return "3.12.13\n"
            return "mock backend CUDA verified"
        cli_calls.append((command, kwargs["env"]))
        return json.dumps({
            "run_dir": str(work_dir),
            "comparison_json": str(report_path),
            "comparison_md": str(work_dir / "comparison_table.md"),
        })

    monkeypatch.setattr(shutil, "which", which)
    namespace = {
        "Path": colab_path,
        "REPO_ROOT": REPO_ROOT,
        "RUN_GPU_STAGES": True,
        "LOCAL_MODEL_PATH": "/content/hf_cache/pinned-snapshot",
        "WEIGHT_DOWNLOAD_SECONDS": 15.0,
        "baseline_cfg": load_baseline_config(REPO_ROOT / "configs" / "baseline.yaml"),
        "os": os,
        "subprocess": SimpleNamespace(run=run, check_output=check_output),
        "sys": sys,
    }
    exec(cells["471cd184"], namespace)
    exec(cells["ab8bcb6e"], namespace)

    assert len(install_cmds) == 2
    assert all(cmd[-2:] == ["--reinstall-package", "ninja"] for cmd in install_cmds)
    assert all("vllm==0.32.0" in cmd for cmd in install_cmds)
    assert "vllm-omni==0.32.0" in install_cmds[1]
    assert ninja_checks == [str(env_dir / "bin" / "ninja") for env_dir in env_dirs.values()]
    (cli_command, cli_env), = cli_calls
    assert cli_command[:2] == [sys.executable, str(REPO_ROOT / "scripts" / "run_poc.py")]
    assert str(env_dirs["omni"] / "bin" / "vllm") in cli_command
    assert cli_env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert "FileNotFoundError: No such file or directory: 'ninja'" in capsys.readouterr().out


def test_colab_notebook_executes_cpu_cells_cleanly_from_checkout():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    client = nbclient.NotebookClient(
        nb,
        timeout=60,
        kernel_name="python3",
        resources={"metadata": {"path": str(REPO_ROOT)}},
    )
    executed = client.execute()

    # Collect all stdout from executed code cells
    stdout_chunks: list[str] = []
    for cell in executed.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", output
            if output.get("output_type") == "stream" and output.get("name") == "stdout":
                stdout_chunks.append(output.get("text", ""))

    combined = "\n".join(stdout_chunks)
    assert "Fixtures Verified : True" in combined
    assert "Omni Deploy Valid : True" in combined
    assert "STOPPING BEFORE GPU STAGES" in combined
    assert "Skipped Cell 5 (RUN_GPU_STAGES is False)." in combined
    assert "Skipped Cell 8 (RUN_GPU_STAGES is False or no GPU run executed)." in combined
