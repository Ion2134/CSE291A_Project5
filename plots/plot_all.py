"""Make every figure: .venv/bin/python plot_all.py (from plots/)."""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in sorted(HERE.glob("plot_*.py")):
    if script.name != "plot_all.py":
        print(f"--- {script.name}")
        runpy.run_path(str(script), run_name="__main__")
