from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .data_utils import load_core_tables, standardize_team_table

KEYS = ["YEAR", "TEAM_NO", "TEAM", "SEED", "ROUND"]
TRAIN_END_YEAR_DEFAULT = 2025
TARGET_YEAR_DEFAULT = 2026


@dataclass
class DatasetBundle:
    team_master: pd.DataFrame
    historical_games: pd.DataFrame
    target_bracket: pd.DataFrame
    feature_columns: List[str]


def build_team_master(data_path: str | Path) -> pd.DataFrame:
    tables = load_core_tables(data_path)

    ken = standardize_team_table(tables["kenpom_bart"], "KEN")
    res = standardize_team_table(tables["resumes"], "RES")
    tsh = standardize_team_table(tables["teamsheet"], "TSH")
    trk = standardize_team_table(tables["teamrankings"], "TRK")
    evn = standardize_team_table(tables["evanmiya"], "EVM")

    master = ken.copy()
    for other in [res, tsh, trk, evn]:
        shared = [c for c in KEYS if c in master.columns and c in other.columns]
        master = master.merge(other, on=shared, how="left", validate="one_to_one")

    master = _add_custom_team_features(master)
    return master


def _add_custom_team_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def exists(*cols: str) -> bool:
        return all(col in out.columns for col in cols)

    if exists("KEN_KADJ_O_RANK", "KEN_KADJ_D_RANK"):
        out["BALANCED_TOP_25_FLAG"] = (
            (out["KEN_KADJ_O_RANK"] <= 25) & (out["KEN_KADJ_D_RANK"] <= 25)
        ).astype(int)
    if exists("KEN_KADJ_D_RANK"):
        out["ELITE_DEFENSE_FLAG"] = (out["KEN_KADJ_D_RANK"] <= 20).astype(int)
    if exists("KEN_KADJ_O_RANK"):
        out["ELITE_OFFENSE_FLAG"] = (out["KEN_KADJ_O_RANK"] <= 20).astype(int)
    if exists("KEN_EFG_PCT_RANK"):
        out["ELITE_SHOOTING_FLAG"] = (out["KEN_EFG_PCT_RANK"] <= 25).astype(int)
    if exists("RES_Q3_Q4_L"):
        out["BAD_LOSS_FLAG"] = (out["RES_Q3_Q4_L"] >= 2).astype(int)
    if exists("TRK_SOS_RANK", "RES_Q1_W"):
        out["BATTLE_TESTED_FLAG"] = (
            (out["TRK_SOS_RANK"] <= 40) & (out["RES_Q1_W"] >= 5)
        ).astype(int)
    if exists("KEN_EXP", "KEN_3PT_PCT", "KEN_TOV_PCT"):
        out["UPSET_PROFILE_FLAG"] = (
            (out["KEN_EXP"] >= out["KEN_EXP"].median())
            & (out["KEN_3PT_PCT"] >= out["KEN_3PT_PCT"].quantile(0.7))
            & (out["KEN_TOV_PCT"] <= out["KEN_TOV_PCT"].quantile(0.3))
        ).astype(int)
    return out


def build_matchup_games(matchups: pd.DataFrame, team_master: pd.DataFrame, train_end_year: int = TRAIN_END_YEAR_DEFAULT) -> pd.DataFrame:
    matchups = matchups.copy()
    matchups.columns = [c.strip().replace(" ", "_").upper() for c in matchups.columns]

    train_matchups = matchups[matchups["YEAR"] <= train_end_year].copy()
    counts = train_matchups.groupby(["YEAR", "CURRENT_ROUND"]).size().reset_index(name="N")
    valid_years = set(counts.groupby("YEAR")["N"].sum().index)
    train_matchups = train_matchups[train_matchups["YEAR"].isin(valid_years)]

    paired_rows = []
    for (year, current_round), grp in train_matchups.groupby(["YEAR", "CURRENT_ROUND"], sort=True):
        grp = grp.sort_values("BY_YEAR_NO", ascending=False).reset_index(drop=True)
        if len(grp) % 2 != 0:
            continue
        for i in range(0, len(grp), 2):
            a = grp.iloc[i]
            b = grp.iloc[i + 1]
            if pd.isna(a["ROUND"]) or pd.isna(b["ROUND"]):
                continue
            if a["ROUND"] == b["ROUND"]:
                # Very rare edge case; skip ambiguous label.
                continue
            a_win = int(a["ROUND"] < b["ROUND"])
            paired_rows.append(
                {
                    "YEAR": year,
                    "CURRENT_ROUND": current_round,
                    "TEAM_A_NO": a["TEAM_NO"],
                    "TEAM_A": a["TEAM"],
                    "SEED_A": a["SEED"],
                    "SCORE_A": a.get("SCORE", np.nan),
                    "ROUND_REACHED_A": a["ROUND"],
                    "TEAM_B_NO": b["TEAM_NO"],
                    "TEAM_B": b["TEAM"],
                    "SEED_B": b["SEED"],
                    "SCORE_B": b.get("SCORE", np.nan),
                    "ROUND_REACHED_B": b["ROUND"],
                    "TEAM_A_WIN": a_win,
                }
            )
    games = pd.DataFrame(paired_rows)
    games = attach_team_features(games, team_master)
    games = add_matchup_differential_features(games)
    games = add_round_context(games)
    return games


def attach_team_features(games: pd.DataFrame, team_master: pd.DataFrame) -> pd.DataFrame:
    left = team_master.copy().drop(columns=[c for c in ["TEAM", "SEED", "ROUND"] if c in team_master.columns])
    right = left.copy()

    left = left.rename(columns={c: f"A_{c}" for c in left.columns if c not in ["YEAR", "TEAM_NO"]})
    right = right.rename(columns={c: f"B_{c}" for c in right.columns if c not in ["YEAR", "TEAM_NO"]})

    out = games.merge(left, left_on=["YEAR", "TEAM_A_NO"], right_on=["YEAR", "TEAM_NO"], how="left")
    out = out.drop(columns=["TEAM_NO"])
    out = out.merge(right, left_on=["YEAR", "TEAM_B_NO"], right_on=["YEAR", "TEAM_NO"], how="left")
    out = out.drop(columns=["TEAM_NO"])
    return out


def add_matchup_differential_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    base = {
        "SEED_DIFF": out["SEED_A"] - out["SEED_B"],
        "HIGHER_SEED_A": (out["SEED_A"] < out["SEED_B"]).astype(int),
    }

    diff_data = {}
    a_cols = [c for c in out.columns if c.startswith("A_")]
    for a_col in a_cols:
        b_col = "B_" + a_col[2:]
        if b_col not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[a_col]) and pd.api.types.is_numeric_dtype(out[b_col]):
            delta = out[a_col] - out[b_col]
            diff_data[f"DIFF_{a_col[2:]}"] = delta
            diff_data[f"ABS_DIFF_{a_col[2:]}"] = delta.abs()

    domain_candidates = [
        "DIFF_KEN_KADJ_EM",
        "DIFF_KEN_BADJ_EM",
        "DIFF_KEN_KADJ_O",
        "DIFF_KEN_KADJ_D",
        "DIFF_KEN_BARTHAG",
        "DIFF_RES_ELO",
        "DIFF_RES_WAB_RANK",
        "DIFF_RES_Q1_W",
        "DIFF_TRK_SOS_RANK",
        "DIFF_EVM_RELATIVE_RATING",
        "DIFF_EVM_TRUE_TEMPO",
        "DIFF_BALANCED_TOP_25_FLAG",
        "DIFF_ELITE_DEFENSE_FLAG",
        "DIFF_BAD_LOSS_FLAG",
        "DIFF_BATTLE_TESTED_FLAG",
    ]
    for c in domain_candidates:
        diff_data.setdefault(c, np.nan)

    return pd.concat([out, pd.DataFrame(base, index=out.index), pd.DataFrame(diff_data, index=out.index)], axis=1)


def add_round_context(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ROUND_OF_64"] = (out["CURRENT_ROUND"] == 64).astype(int)
    out["ROUND_OF_32"] = (out["CURRENT_ROUND"] == 32).astype(int)
    out["SWEET_16"] = (out["CURRENT_ROUND"] == 16).astype(int)
    out["ELITE_8"] = (out["CURRENT_ROUND"] == 8).astype(int)
    out["FINAL_4"] = (out["CURRENT_ROUND"] == 4).astype(int)
    out["TITLE_GAME"] = (out["CURRENT_ROUND"] == 2).astype(int)
    return out


def choose_feature_columns(games: pd.DataFrame) -> List[str]:
    feature_cols = [
        c
        for c in games.columns
        if c.startswith("DIFF_") or c.startswith("ABS_DIFF_") or c in {
            "SEED_DIFF",
            "HIGHER_SEED_A",
            "ROUND_OF_64",
            "ROUND_OF_32",
            "SWEET_16",
            "ELITE_8",
            "FINAL_4",
            "TITLE_GAME",
        }
    ]
    feature_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(games[c]) and not games[c].isna().all()
    ]

    preferred = [
        "SEED_DIFF",
        "HIGHER_SEED_A",
        "DIFF_KEN_KADJ_EM",
        "DIFF_KEN_BADJ_EM",
        "DIFF_KEN_KADJ_O",
        "DIFF_KEN_KADJ_D",
        "DIFF_KEN_BARTHAG",
        "DIFF_KEN_EXP",
        "DIFF_KEN_TALENT",
        "DIFF_KEN_3PT_PCT",
        "DIFF_KEN_EFG_PCT",
        "DIFF_KEN_TOV_PCT",
        "DIFF_KEN_OREB_PCT",
        "DIFF_RES_ELO",
        "DIFF_RES_Q1_W",
        "DIFF_RES_Q1_PLUS_Q2_W",
        "DIFF_RES_Q3_Q4_L",
        "DIFF_TRK_SOS_RANK",
        "DIFF_TRK_TR_RATING",
        "DIFF_TRK_CONSISTENCY_TR_RATING",
        "DIFF_EVM_RELATIVE_RATING",
        "DIFF_EVM_TRUE_TEMPO",
        "DIFF_EVM_KILLSHOTS_MARGIN",
        "DIFF_BALANCED_TOP_25_FLAG",
        "DIFF_ELITE_DEFENSE_FLAG",
        "DIFF_ELITE_OFFENSE_FLAG",
        "DIFF_BAD_LOSS_FLAG",
        "DIFF_BATTLE_TESTED_FLAG",
        "ROUND_OF_64",
        "ROUND_OF_32",
        "SWEET_16",
        "ELITE_8",
        "FINAL_4",
        "TITLE_GAME",
    ]
    chosen = [c for c in preferred if c in feature_cols and not games[c].isna().all()]
    if len(chosen) < 10:
        chosen = feature_cols
    return chosen


def build_target_bracket(team_master: pd.DataFrame, target_year: int = TARGET_YEAR_DEFAULT) -> pd.DataFrame:
    target = team_master[team_master["YEAR"] == target_year].copy()
    target = target.sort_values(["SEED", "TEAM"]).reset_index(drop=True)
    return target


def build_datasets(data_path: str | Path, train_end_year: int = TRAIN_END_YEAR_DEFAULT, target_year: int = TARGET_YEAR_DEFAULT) -> DatasetBundle:
    tables = load_core_tables(data_path)
    team_master = build_team_master(data_path)
    historical_games = build_matchup_games(tables["matchups"], team_master, train_end_year=train_end_year)
    feature_columns = choose_feature_columns(historical_games)
    target_bracket = build_target_bracket(team_master, target_year=target_year)
    return DatasetBundle(
        team_master=team_master,
        historical_games=historical_games,
        target_bracket=target_bracket,
        feature_columns=feature_columns,
    )
