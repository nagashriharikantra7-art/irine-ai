"""Run Uvicorn with the optional depth runtime and existing project packages."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_PYTHON = PROJECT_ROOT / "venv" / "bin" / "python"

if not BASE_PYTHON.is_file():
    raise FileNotFoundError(f"Existing project interpreter not found: {BASE_PYTHON}")

base_site = subprocess.check_output(
    [
        str(BASE_PYTHON),
        "-c",
        "import sysconfig; print(sysconfig.get_paths()['purelib'])",
    ],
    text=True,
).strip()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, base_site)

from uvicorn.main import main

main()
