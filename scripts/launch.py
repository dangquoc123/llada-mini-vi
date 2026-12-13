"""Chạy một script .sh ở nền, tách khỏi terminal.

    python scripts/launch.py scripts/run_e1.sh   # log: results/run_e1.log
    kill -- -$(cat results/run_e1.pid)          # dừng
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
script = Path(sys.argv[1]).resolve()
(ROOT / "results").mkdir(exist_ok=True)
log = open(ROOT / "results" / f"{script.stem}.log", "a")
env = dict(os.environ, PY=os.environ.get("PY", sys.executable), PYTHONUNBUFFERED="1")
p = subprocess.Popen(["bash", str(script)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
                     start_new_session=True)
subprocess.Popen(["caffeinate", "-i", "-w", str(p.pid)], start_new_session=True)
(ROOT / "results" / f"{script.stem}.pid").write_text(str(p.pid))
print(f"đã chạy {script.name}, pid {p.pid}, nhật ký results/{script.stem}.log")
