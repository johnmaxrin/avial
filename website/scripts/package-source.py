"""Build a reproducible source archive without generated files."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

root = Path(__file__).resolve().parent.parent
files = [root / p for p in ("config.toml", "README.md", ".gitignore")]
for folder in ("content", "templates", "data", "static", "scripts"):
    files.extend(p for p in (root / folder).rglob("*")
                 if p.is_file() and p.suffix != ".zip" and "__pycache__" not in p.parts)
with ZipFile(root / "static" / "dhir-zola-source.zip", "w") as archive:
    for path in sorted(files):
        name = "website/" + path.relative_to(root).as_posix()
        archive.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
