"""Install optional depth-model dependencies without changing the existing venv."""

from __future__ import annotations

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_PYTHON = PROJECT_ROOT / "venv" / "bin" / "python"
DEPTH_ENV = PROJECT_ROOT / ".depth-runtime"


def main() -> None:
    """Create an isolated optional runtime without editing the existing venv."""
    if not BASE_PYTHON.is_file():
        raise FileNotFoundError(
            f"Existing project interpreter not found: {BASE_PYTHON}"
        )

    if not DEPTH_ENV.exists():
        subprocess.run(
            [
                str(BASE_PYTHON),
                "-m",
                "venv",
                "--system-site-packages",
                str(DEPTH_ENV),
            ],
            check=True,
        )

    subprocess.run(
        [
            str(DEPTH_ENV / "bin" / "python"),
            "-m",
            "pip",
            "install",
            "-r",
            str(PROJECT_ROOT / "requirements-depth.txt"),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
