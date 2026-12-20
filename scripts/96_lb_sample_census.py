"""Census of 2023 linebacker skill drills. Samples stay too small to rank."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_type.eq("SKILL_DRILLS_LB")].copy()
    rows = []
    for drill, g in tracking.groupby("drill_name"):
        rows.append(
            {
                "drill": drill,
                "events": int(g.event_id.nunique()),
                "players": int(g.nfl_id.nunique()),
                "years": sorted(int(y) for y in g.draft_year.dropna().unique()),
            }
        )
    report = {
        "drills": rows,
        "players": int(tracking.nfl_id.nunique()),
        "note": "LB skill drills exist only in 2023 and stay too small to rank.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
