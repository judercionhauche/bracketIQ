from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable
import zipfile
import pandas as pd


BASE_KEYS = ["YEAR", "TEAM NO", "TEAM", "SEED", "ROUND"]


def _read_csv_from_zip(zip_path: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as fh:
            return pd.read_csv(fh)


def discover_csvs(data_path: str | Path) -> list[str]:
    data_path = Path(data_path)
    if data_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(data_path) as zf:
            return sorted([name for name in zf.namelist() if name.lower().endswith(".csv")])
    return sorted([p.name for p in data_path.glob("*.csv")])


def read_csv(data_path: str | Path, name: str) -> pd.DataFrame:
    data_path = Path(data_path)
    if data_path.suffix.lower() == ".zip":
        return _read_csv_from_zip(data_path, name)
    return pd.read_csv(data_path / name)


def load_core_tables(data_path: str | Path) -> Dict[str, pd.DataFrame]:
    tables = {
        "matchups": read_csv(data_path, "Tournament Matchups.csv"),
        "kenpom_bart": read_csv(data_path, "KenPom Barttorvik.csv"),
        "resumes": read_csv(data_path, "Resumes.csv"),
        "teamsheet": read_csv(data_path, "Teamsheet Ranks.csv"),
        "teamrankings": read_csv(data_path, "TeamRankings.csv"),
        "evanmiya": read_csv(data_path, "EvanMiya.csv"),
    }
    return tables


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [
        col.strip()
        .replace("%", "_pct")
        .replace("&", "and")
        .replace("/", "_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace(".", "")
        .replace("__", "_")
        .upper()
        for col in out.columns
    ]
    return out


def standardize_team_table(df: pd.DataFrame, prefix: str, key_cols: Iterable[str] = BASE_KEYS) -> pd.DataFrame:
    out = clean_column_names(df)
    key_cols = [c.replace(" ", "_").upper() for c in key_cols]
    rename_map = {}
    for c in out.columns:
        if c not in key_cols:
            rename_map[c] = f"{prefix}_{c}"
    out = out.rename(columns=rename_map)
    return out
