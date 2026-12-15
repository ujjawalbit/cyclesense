"""Central configuration, file paths, and schema constants for CycleSense."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
APP_DIR = PROJECT_ROOT / "app"

RAW_DATETIME_COLUMN = "datetime"
TARGET_COLUMN = "count"
LEAKAGE_COLUMNS = ("casual", "registered", "count")

RAW_INPUT_COLUMNS = [
    "datetime",
    "season",
    "holiday",
    "workingday",
    "weather",
    "temp",
    "atemp",
    "humidity",
    "windspeed",
]

CATEGORICAL_FEATURES = ["season", "weather"]

SEASON_LABELS = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter",
}

WEATHER_LABELS = {
    1: "Clear / Few Clouds",
    2: "Mist / Cloudy",
    3: "Light Snow / Light Rain",
    4: "Heavy Rain / Snow / Fog",
}

RANDOM_STATE = 42


def resolve_data_path(filename: str) -> Path:
    """Resolve a dataset CSV path in data/ with fallback to project root."""
    candidate = DATA_DIR / filename
    if candidate.exists():
        return candidate
    fallback = PROJECT_ROOT / filename
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Could not find '{filename}' in '{DATA_DIR}' or '{PROJECT_ROOT}'."
    )
