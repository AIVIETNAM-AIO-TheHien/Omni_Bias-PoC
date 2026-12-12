"""Validate notebooks/mini_poc_colab.ipynb structure and execute all CPU-safe cells."""

from __future__ import annotations

from pathlib import Path

import nbclient
import nbformat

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
