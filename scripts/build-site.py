"""Package the static site with its linked research records."""

import argparse
from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, nargs="?", default=ROOT / "dist",
        help="new output directory (default: dist/ in the repository)",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output.is_relative_to(ROOT / tree) for tree in ("public", "src", "scripts")):
        parser.error("choose an output directory outside public/, src/, and scripts/")
    if output.exists():
        parser.error(f"{output} already exists. Choose a fresh output directory.")

    index = (ROOT / "public/index.html").read_text(encoding="utf-8")
    # The root landing page uses the same relative links as public/index.html.
    head = '<meta charset="utf-8">'
    entry = index.replace(head, f'{head}\n  <base href="public/">', 1)
    if entry == index:
        raise ValueError("public/index.html is missing its charset declaration")

    files = [
        ROOT / name for name in (
            "README.md", "lake-manifest.json", "lakefile.toml",
            "lean-toolchain", "scripts/build-site.py", "scripts/verify-all.sh",
        )
    ]
    for tree, extensions in (
        ("public", {".html", ".css"}),
        ("src", {
            ".md", ".lean", ".py", ".json", ".csv", ".sha256", ".toml",
            ".lock", ".tex", ".bib", ".pdf", ".png", ".sh",
        }),
    ):
        files.extend(
            path for path in (ROOT / tree).rglob("*")
            if path.suffix in extensions and path.is_file()
            and not any(part.startswith(".") or part == "__pycache__"
                        for part in path.relative_to(ROOT).parts)
        )

    output.mkdir(parents=True)
    for source in files:
        target = output / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, target)
    (output / "index.html").write_text(entry, encoding="utf-8")
    print(f"Site built at {output}")


if __name__ == "__main__":
    main()
