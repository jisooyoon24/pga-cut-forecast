"""Build the versioned local artifact for the selected PGA cut forecast."""

import subprocess
from pathlib import Path

from dsm_project.artifacts.pga_cut import package_pga_cut


def main() -> None:
    """Record the source checkout and write the local model bundle."""
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    changes = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            "src",
            "scripts",
            "configs",
            "pyproject.toml",
            "uv.lock",
        ],
        cwd=root,
        text=True,
    )
    output = package_pga_cut(
        root, source_revision=revision, source_tree_modified=bool(changes)
    )
    print(f"Saved and verified local cut forecast: {output.relative_to(root)}")


if __name__ == "__main__":
    main()
