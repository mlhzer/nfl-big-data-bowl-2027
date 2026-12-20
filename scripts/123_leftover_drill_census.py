"""Census of leftover Combine drills that were too small or renamed.

Do not rank a board from these samples until n and football-sense checks exist.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

PROC = ROOT / "data" / "processed"
DRILLS = [
    "WAVE_DRILL",
    "SHUFFLE_SPRINT_AND_COD_DRILL",
    "FOUR_BAG_SHUFFLE_DRILL",
    "HOOK_ROUTE_RIGHT",
    "IN_ROUTE_LEFT",
    "CORNER_ROUTE",
    "WHEEL_ROUTE_LEFT",
    "FLAT_ROUTE_LEFT",
    "END_ZONE_FADE_RIGHT",
]


def main() -> None:
    tracking = pd.read_parquet(PROC / "combine_tracking.parquet")
    tracking = tracking[tracking.entity_type.eq("PLAYER")].copy()
    players = pd.read_parquet(PROC / "players.parquet")
    combine = pd.read_parquet(PROC / "combine_results.parquet")
    meta = players.merge(combine[["nfl_id", "combine_position"]], on="nfl_id", how="left")
    report = {}
    for drill in DRILLS:
        sub = tracking[tracking.drill_name.eq(drill)]
        events = sub.groupby("event_id").agg(nfl_id=("nfl_id", "first"), n_frames=("time", "size")).reset_index()
        events = events.merge(meta[["nfl_id", "draft_year", "combine_position"]], on="nfl_id", how="left")
        report[drill] = {
            "events": int(len(events)),
            "players": int(sub.nfl_id.nunique()) if len(sub) else 0,
            "years": {str(int(y)): int(n) for y, n in events.groupby("draft_year").size().items()} if len(events) else {},
            "positions": events.combine_position.value_counts().to_dict() if len(events) else {},
        }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
