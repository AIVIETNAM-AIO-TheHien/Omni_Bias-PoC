import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["AGENTS.md", "README.md", *[f"docs/{name}.md" for name in ("STATUS", "ROADMAP", "ARCHITECTURE", "DECISIONS", "METHODOLOGY", "PLANS")]]


def test_required_documents_exist():
    assert all((ROOT / name).is_file() for name in REQUIRED)


def test_local_markdown_links_resolve():
    # Covers ordinary inline Markdown links in the starter, not all Markdown syntax or anchors.
    missing = []
    for path in [ROOT / "AGENTS.md", ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
        for target in re.findall(r"\[[^\]]+\]\(([^\s)]+)\)", path.read_text(encoding="utf-8")):
            uri = urlsplit(target)
            if uri.scheme or uri.netloc or not uri.path:
                continue
            if not (path.parent / unquote(uri.path)).exists():
                missing.append(f"{path.relative_to(ROOT)}: {target}")
    assert not missing, missing
