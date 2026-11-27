"""Record the current machine's environment for the reproducibility checklist.

Run on the machine(s) that produced the midterm results (Windows) and on any
machine that reruns the pipeline:
    python scripts/capture_environment.py
Writes results/environment/<hostname>_<date>.json. No secrets are recorded:
API keys are reported only as "set" / "not set".
"""
import importlib.metadata as md
import json
import os
import platform
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PACKAGES = ["pandas", "numpy", "scikit-learn", "scipy", "matplotlib", "seaborn", "torch",
            "transformers", "accelerate", "sentencepiece", "google-genai", "ollama",
            "langdetect", "spacy", "python-dotenv", "tqdm"]


def run(cmd):
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60
        )
        return (r.stdout or r.stderr).strip()
    except Exception as e:
        return f"unavailable ({type(e).__name__})"


info = {
    "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "hostname_hint": socket.gethostname()[:3] + "…",   # truncated on purpose
    "os": f"{platform.system()} {platform.release()} ({platform.version()})",
    "machine": platform.machine(),
    "python": platform.python_version(),
    "python_executable_in_venv": ".venv" in os.sys.executable,
    "packages": {},
    "git_commit": run(["git", "rev-parse", "HEAD"]),
    "git_dirty": bool(run(["git", "status", "--porcelain"])),
    "gemini_api_key": "set" if os.getenv("GEMINI_API_KEY") else "not set",
}
for p in PACKAGES:
    try:
        info["packages"][p] = md.version(p)
    except md.PackageNotFoundError:
        info["packages"][p] = None
try:
    import torch  # noqa: F401
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except Exception:  # noqa: BLE001
    info["cuda_available"] = None
if shutil.which("ollama"):
    info["ollama_version"] = run(["ollama", "--version"])
    info["ollama_models"] = run(["ollama", "list"])
    show = run(["ollama", "show", "qwen2.5:3b", "--modelfile"])
    info["qwen2.5_3b_modelfile_from_line"] = next((l for l in show.splitlines() if l.startswith("FROM")), show[:300])
else:
    info["ollama_version"] = "ollama not on PATH"

out = Path("results/environment")
out.mkdir(parents=True, exist_ok=True)
f = out / f"env_{platform.system().lower()}_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
f.write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps(info, indent=2))
print("\nSaved:", f, "\nCommit this file and paste the Python/package versions into results/phase10/reproducibility_checklist.md.")
