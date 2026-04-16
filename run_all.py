import sys
from pathlib import Path

# Ensure src/ is on the path
SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

from config import DATA_FILE

# ── Step 0: Generate dataset if needed ────────────────────────────────────
if not DATA_FILE.exists():
    print("► Dataset not found. Generating …")
    import subprocess, sys as _sys
    subprocess.run(
        [_sys.executable,
         str(Path(__file__).parent / "data" / "generate_data.py")],
        check=True
    )
else:
    print(f"► Dataset found: {DATA_FILE}")

# ── Step 1: Run full training + evaluation pipeline ───────────────────────
from train import run
run()
