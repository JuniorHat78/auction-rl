import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence


def create_run_dir(base_dir: str = "runs") -> Path:
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = Path(base_dir) / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_manifest(run_dir: Path, data: Mapping[str, Any]) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(data, indent=2))


def append_metrics(path: Path, fieldnames: Sequence[str], row: Mapping[str, Any]) -> None:
    is_new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
