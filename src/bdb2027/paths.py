from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "figures"
WRITEUP = ROOT / "writeup"

COMBINE_TRACKING = DATA_RAW / "combine_tracking.csv"
COMBINE_RESULTS = DATA_RAW / "combine_results.csv"
PLAYERS = DATA_RAW / "players.csv"
PLAYER_PLAY = DATA_RAW / "player_play.csv"
GAMES = DATA_RAW / "games.csv"
CAREER = DATA_RAW / "player_career_successes.csv"
GAME_TRACKING = {
    2023: DATA_RAW / "game_tracking_2023.csv",
    2024: DATA_RAW / "game_tracking_2024.csv",
    2025: DATA_RAW / "game_tracking_2025.csv",
}

METERS_PER_YARD = 0.9144
YARDS_PER_METER = 1.0 / METERS_PER_YARD
