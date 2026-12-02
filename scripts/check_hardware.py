"""Run with ``uv run python scripts/check_hardware.py`` to record the M0 gate."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from dexcollab.utils.hardware import hardware_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/logs/m0_hardware.json"))
    args = parser.parse_args()
    report = hardware_report()
    report["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
