"""Time and memory per dataset size. Run: python -m scripts.benchmark"""
import json
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.cleaning import clean
from src.data_generation import generate_raw

ROOT = Path(__file__).resolve().parents[1]


def measure(n_rows):
    result = {"rows": n_rows}

    def timed(name, func):
        start = time.perf_counter()
        value = func()
        result[name] = round(time.perf_counter() - start, 2)
        return value

    raw = timed("generate_s", lambda: generate_raw(n_rows))
    cleaned, _ = timed("clean_s", lambda: clean(raw))
    with tempfile.TemporaryDirectory() as tmp:
        for ext in ("csv", "parquet"):
            path = Path(tmp) / f"clean.{ext}"
            write = getattr(cleaned, f"to_{ext}")
            timed(f"write_{ext}_s", lambda: write(path, index=False))
            result[f"{ext}_mb"] = round(path.stat().st_size / 1e6, 1)
    result["raw_frame_mb"] = round(raw.memory_usage(deep=True).sum() / 1e6, 1)
    # ru_maxrss is in KB on Linux and bytes on macOS. Not available on Windows.
    unit = 1e6 if sys.platform == "darwin" else 1e3
    result["peak_process_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit)
    return result


def main():
    if len(sys.argv) > 1:
        print(json.dumps(measure(int(sys.argv[1]))))
        return
    rows = []
    for n in (100_000, 1_000_000, 3_000_000):
        # A new process per size keeps the peak memory figures separate
        out = subprocess.run([sys.executable, "-m", "scripts.benchmark", str(n)],
                             capture_output=True, text=True, check=True, cwd=ROOT)
        rows.append(json.loads(out.stdout))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "benchmark.csv", index=False)
    print(table.T.to_string())
    print(platform.python_version(), platform.system())


if __name__ == "__main__":
    main()
