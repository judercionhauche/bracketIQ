from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd

from .modeling import TrainedModels, ensemble_predict_proba


ROUND_LABELS = {64: "R32", 32: "S16", 16: "E8", 8: "F4", 4: "F2", 2: "CHAMP"}


@dataclass
class SimulationResult:
    team_probabilities: pd.DataFrame
    final_four: List[str]
    champion: str
    first_round_matchups: pd.DataFrame



def _seed_slot_map() -> Dict[int, int]:
    return {1: 1, 16: 1, 8: 2, 9: 2, 5: 3, 12: 3, 4: 4, 13: 4, 6: 5, 11: 5, 3: 6, 14: 6, 7: 7, 10: 7, 2: 8, 15: 8}



def infer_2026_bracket_slots(target_teams: pd.DataFrame) -> pd.DataFrame:
    df = target_teams.copy()
    df = df[df["SEED"].between(1, 16)].copy()

    regions = ["East", "West", "South", "Midwest"]
    rating_col = "KEN_KADJ_EM" if "KEN_KADJ_EM" in df.columns else "TEAM_NO"
    rows = []
    slot_map = _seed_slot_map()

    for seed in sorted(df["SEED"].unique()):
        seed_df = df[df["SEED"] == seed].sort_values([rating_col, "TEAM"], ascending=[False, True]).reset_index(drop=True)
        if len(seed_df) == 0:
            continue
        take = min(4, len(seed_df))
        seed_df = seed_df.iloc[:take].copy()
        order = regions if seed % 2 == 1 else list(reversed(regions))
        seed_df["REGION"] = order[:take]
        rows.append(seed_df)

    bracket = pd.concat(rows, ignore_index=True)
    bracket["SLOT_IN_REGION"] = bracket["SEED"].map(slot_map)
    return bracket.sort_values(["REGION", "SLOT_IN_REGION", "SEED", "TEAM"]).reset_index(drop=True)



def _team_lookup(team_master: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in team_master.columns if pd.api.types.is_numeric_dtype(team_master[c]) or c in ["YEAR", "TEAM_NO", "TEAM", "SEED"]]
    return team_master[cols].drop_duplicates(subset=["YEAR", "TEAM_NO"]).set_index(["YEAR", "TEAM_NO"]).sort_index()



def _build_feature_row(team_a: pd.Series, team_b: pd.Series, feature_columns: List[str], round_number: int) -> pd.DataFrame:
    data = {}
    for feature in feature_columns:
        if feature == "SEED_DIFF":
            data[feature] = team_a["SEED"] - team_b["SEED"]
        elif feature == "HIGHER_SEED_A":
            data[feature] = int(team_a["SEED"] < team_b["SEED"])
        elif feature == "ROUND_OF_64":
            data[feature] = int(round_number == 64)
        elif feature == "ROUND_OF_32":
            data[feature] = int(round_number == 32)
        elif feature == "SWEET_16":
            data[feature] = int(round_number == 16)
        elif feature == "ELITE_8":
            data[feature] = int(round_number == 8)
        elif feature == "FINAL_4":
            data[feature] = int(round_number == 4)
        elif feature == "TITLE_GAME":
            data[feature] = int(round_number == 2)
        elif feature.startswith("DIFF_"):
            raw = feature[5:]
            data[feature] = team_a.get(raw, np.nan) - team_b.get(raw, np.nan)
        elif feature.startswith("ABS_DIFF_"):
            raw = feature[9:]
            data[feature] = abs(team_a.get(raw, np.nan) - team_b.get(raw, np.nan))
        else:
            data[feature] = np.nan
    return pd.DataFrame([data])



def _predict_matchup(team_a: pd.Series, team_b: pd.Series, trained: TrainedModels, round_number: int) -> float:
    X = _build_feature_row(team_a, team_b, trained.feature_columns, round_number)
    return float(ensemble_predict_proba(trained, X)[0])



def _play_region(region_df: pd.DataFrame, lookup: pd.DataFrame, trained: TrainedModels, rng: np.random.Generator, counter: Dict[str, Dict[str, int]]) -> pd.Series:
    advancing = []
    for _, row in region_df.sort_values(["SLOT_IN_REGION", "SEED", "TEAM"]).iterrows():
        team = lookup.loc[(row["YEAR"], row["TEAM_NO"])].copy()
        team["TEAM"] = row["TEAM"]
        team["SEED"] = row["SEED"]
        team["YEAR"] = row["YEAR"]
        advancing.append(team)

    current_round = 64
    while len(advancing) > 1:
        winners = []
        round_label = ROUND_LABELS[current_round]
        for i in range(0, len(advancing), 2):
            team_a = advancing[i]
            team_b = advancing[i + 1]
            p_a = _predict_matchup(team_a, team_b, trained, current_round)
            winner = team_a if rng.random() < p_a else team_b
            # Only increment for rounds before Final Four
            if round_label != "F4":
                counter[winner["TEAM"]][round_label] += 1
            winners.append(winner)
        advancing = winners
        current_round //= 2
    # Do NOT increment F4 here; handle in main simulation loop
    return advancing[0]



def simulate_tournament(bracket_slots: pd.DataFrame, team_master: pd.DataFrame, trained: TrainedModels, n_sims: int = 10000, seed: int = 42) -> SimulationResult:
    rng = np.random.default_rng(seed)
    lookup = _team_lookup(team_master)
    teams = bracket_slots[["TEAM", "REGION"]].drop_duplicates().copy()
    counter = {team: {"R32": 0, "S16": 0, "E8": 0, "F4": 0, "F2": 0, "CHAMP": 0} for team in teams["TEAM"]}

    regions = [g.copy() for _, g in bracket_slots.groupby("REGION", sort=False)]
    semifinal_pairs = [(0, 1), (2, 3)]

    first_round_rows = []
    for region_df in regions:
        ordered = region_df.sort_values(["SLOT_IN_REGION", "SEED", "TEAM"]).reset_index(drop=True)
        for i in range(0, len(ordered), 2):
            a = ordered.iloc[i]
            b = ordered.iloc[i + 1]
            team_a = lookup.loc[(a["YEAR"], a["TEAM_NO"])].copy(); team_a["SEED"] = a["SEED"]; team_a["TEAM"] = a["TEAM"]
            team_b = lookup.loc[(b["YEAR"], b["TEAM_NO"])].copy(); team_b["SEED"] = b["SEED"]; team_b["TEAM"] = b["TEAM"]
            p_a = _predict_matchup(team_a, team_b, trained, 64)
            first_round_rows.append({
                "REGION": a["REGION"],
                "TEAM_A": a["TEAM"],
                "SEED_A": a["SEED"],
                "TEAM_B": b["TEAM"],
                "SEED_B": b["SEED"],
                "TEAM_A_WIN_PROB": p_a,
                "TEAM_B_WIN_PROB": 1 - p_a,
            })

    for _ in range(n_sims):
        region_champs = []
        for region_df in regions:
            champ = _play_region(region_df, lookup, trained, rng, counter)
            region_champs.append(champ)

        # Increment F4 for each unique region champion (should be 4 per sim)
        for champ in region_champs:
            counter[champ["TEAM"]]["F4"] += 1

        title_teams = []
        for idx_a, idx_b in semifinal_pairs:
            team_a = region_champs[idx_a]
            team_b = region_champs[idx_b]
            p_a = _predict_matchup(team_a, team_b, trained, 4)
            winner = team_a if rng.random() < p_a else team_b
            counter[winner["TEAM"]]["F2"] += 1
            title_teams.append(winner)

        p_a = _predict_matchup(title_teams[0], title_teams[1], trained, 2)
        champ = title_teams[0] if rng.random() < p_a else title_teams[1]
        counter[champ["TEAM"]]["CHAMP"] += 1

    probs = pd.DataFrame(counter).T.reset_index().rename(columns={"index": "TEAM"})
    probs = probs.merge(teams, on="TEAM", how="left")
    for col in ["R32", "S16", "E8", "F4", "F2", "CHAMP"]:
        probs[col] = probs[col] / n_sims
        probs[col] = probs[col].clip(0, 1)  # Clamp to [0, 1]
    probs = probs.sort_values(["CHAMP", "F4", "E8"], ascending=False).reset_index(drop=True)

    return SimulationResult(
        team_probabilities=probs,
        final_four=probs.head(4)["TEAM"].tolist(),
        champion=probs.iloc[0]["TEAM"],
        first_round_matchups=pd.DataFrame(first_round_rows),
    )
