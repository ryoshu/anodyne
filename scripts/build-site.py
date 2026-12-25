"""Package the anodynelabs.org static site with its linked research records."""

import argparse
import re
from pathlib import Path
from shutil import copy2, rmtree


ROOT = Path(__file__).resolve().parents[1]


def rewrite_public_html_for_webroot(html: str, rel_public_path: Path) -> str:
    """Adjust relative links to repo-root assets when public/ is flattened to dist/.

    In a git checkout, public/ sits one level below the repo root:
      - public/index.html               links to ../src/... and ../README.md
      - public/research/index.html      links to ../../src/... and ../../README.md
      - public/research/<t>/<p>.html    links to ../../../src/...
    When deployed at the webroot (dist/index.html, dist/research/..., dist/src/...),
    each of those repo-root paths needs one fewer leading "../".
    """
    depth = len(rel_public_path.parent.parts)  # 0 for public/index.html, 1 for public/research/index.html, etc.
    checkout_prefix = "../" * (depth + 1)
    deploy_prefix = "../" * depth

    def replace_href(match: re.Match) -> str:
        href = match.group(1)
        for target in ("src/", "blog/", "README.md"):
            full = checkout_prefix + target
            if href.startswith(full):
                return f'href="{deploy_prefix}{href[len(checkout_prefix):]}"'
        return match.group(0)

    return re.sub(r'href="([^"]+)"', replace_href, html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, nargs="?", default=ROOT / "dist",
        help="output directory (default: dist/ in the repository)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="replace the output directory if it already exists",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output == ROOT or output.is_relative_to(ROOT / tree) for tree in ("public", "src", "scripts", ".git")):
        parser.error("choose an output directory outside public/, src/, scripts/, and .git/")
    if output.exists():
        if args.force:
            rmtree(output)
        else:
            parser.error(f"{output} already exists. Pass --force or choose a fresh output directory.")

    output.mkdir(parents=True)

    # 1. Copy public/ directly to the webroot of output (anodynelabs.org/ and anodynelabs.org/research/...)
    public_root = ROOT / "public"
    for path in sorted(public_root.rglob("*")):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(public_root).parts):
            continue
        if path.suffix not in {".html", ".css"}:
            continue
        rel = path.relative_to(public_root)
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".html":
            text = path.read_text(encoding="utf-8")
            target.write_text(rewrite_public_html_for_webroot(text, rel), encoding="utf-8")
        else:
            copy2(path, target)

    # 2. Copy repo-root metadata/scripts and src/ research records so all source links resolve on the deployed site.
    root_files = [
        ROOT / name for name in (
            "README.md", "lake-manifest.json", "lakefile.toml",
            "lean-toolchain", "scripts/build-site.py", "scripts/verify-all.sh",
        )
    ]
    src_extensions = {
        ".md", ".lean", ".py", ".json", ".jsonl", ".csv", ".sha256", ".toml",
        ".lock", ".tex", ".bib", ".pdf", ".png", ".sh",
    }
    src_files = [
        path for path in (ROOT / "src").rglob("*")
        if path.suffix in src_extensions and path.is_file()
        and not any(part.startswith(".") or part == "__pycache__"
                    for part in path.relative_to(ROOT / "src").parts)
    ]
    extra_md_files = [
        path for path in (ROOT / "blog").rglob("*.md")
        if path.is_file()
    ]
    for source in root_files + src_files + extra_md_files:
        target = output / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, target)

    print(f"Site built at {output}")


if __name__ == "__main__":
    main()
