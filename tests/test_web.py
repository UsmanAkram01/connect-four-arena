from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_web_page_lists_every_file_in_src():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    missing = [path.name for path in (ROOT / "src").glob("*.*") if f'"src/{path.name}"' not in page]
    assert missing == []


def test_web_page_lists_the_theme():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    assert '".streamlit/config.toml"' in page
