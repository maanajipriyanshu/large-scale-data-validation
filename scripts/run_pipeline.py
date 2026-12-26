"""Generate, validate, clean and save. Run: python -m scripts.run_pipeline"""
import json
from pathlib import Path

from src.cleaning import clean
from src.data_generation import generate_raw
from src.validation import quality_report

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw_dir, out_dir = ROOT / "data" / "raw", ROOT / "data" / "processed"
    for folder in (raw_dir, out_dir, ROOT / "results"):
        folder.mkdir(parents=True, exist_ok=True)

    raw = generate_raw()
    cleaned, quarantine = clean(raw)
    raw.to_csv(raw_dir / "sensor_data.csv", index=False)
    cleaned.to_csv(out_dir / "clean_sensor_data.csv", index=False)
    quarantine.to_csv(out_dir / "quarantine.csv", index=False)

    summary = {
        "raw_rows": len(raw),
        "clean_rows": len(cleaned),
        "quarantined": quarantine["reason"].value_counts().to_dict(),
        "clean_data_check": quality_report(cleaned),
    }
    (ROOT / "results" / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
