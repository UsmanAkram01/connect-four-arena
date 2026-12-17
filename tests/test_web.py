from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_web_page_lists_every_python_file_in_src():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    missing = [path.name for path in (ROOT / "src").glob("*.py") if f'"src/{path.name}"' not in page]
    assert missing == []
