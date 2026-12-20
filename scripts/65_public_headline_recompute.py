"""Recompute the public-notebook headline checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from bdb2027.headline import recompute  # noqa: E402


def main() -> None:
    report = recompute()
    out = ROOT / "outputs" / "public_headline_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
