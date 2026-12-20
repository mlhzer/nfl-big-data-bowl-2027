"""Position-group maps used throughout the competition."""

from __future__ import annotations

POSITION_GROUP = {
    "WR": "SKILL",
    "TE": "SKILL",
    "RB": "SKILL",
    "FB": "SKILL",
    "CB": "DB",
    "DB": "DB",
    "FS": "DB",
    "SS": "DB",
    "S": "DB",
    "T": "OL",
    "G": "OL",
    "C": "OL",
    "OL": "OL",
    "OT": "OL",
    "OG": "OL",
    "DE": "DL",
    "DT": "DL",
    "NT": "DL",
    "DL": "DL",
    "OLB": "LB",
    "ILB": "LB",
    "MLB": "LB",
    "LB": "LB",
}

COMBINE_POS_GROUP = {
    "WR": "SKILL",
    "TE": "SKILL",
    "RB": "SKILL",
    "FB": "SKILL",
    "CB": "DB",
    "DB": "DB",
    "S": "DB",
    "SAF": "DB",
    "OL": "OL",
    "OT": "OL",
    "OG": "OL",
    "C": "OL",
    "DL": "DL",
    "DT": "DL",
    "DE": "DL",
    "EDGE": "DL",
    "LB": "LB",
    "OLB": "LB",
    "ILB": "LB",
}


def group_nfl_position(pos: str | None) -> str:
    if pos is None:
        return "OTHER"
    return POSITION_GROUP.get(str(pos).upper(), "OTHER")


def group_combine_position(pos: str | None) -> str:
    if pos is None:
        return "OTHER"
    return COMBINE_POS_GROUP.get(str(pos).upper(), group_nfl_position(pos))
