from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


def save_seed_summary(team_master: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = team_master.copy()
    if "ROUND" not in df.columns:
        return pd.DataFrame()
    summary = (
        df.groupby("SEED")
        .agg(
            teams=("TEAM", "count"),
            avg_round=("ROUND", "mean"),
            median_round=("ROUND", "median"),
        )
        .reset_index()
        .sort_values("SEED")
    )
    summary.to_csv(output_dir / "seed_summary.csv", index=False)
    return summary



def save_simulation_outputs(sim_result, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Always merge SEED, REGION, and advanced stats from target_bracket_slots.csv
    bracket_path = output_dir / "target_bracket_slots.csv"
    team_probs = sim_result.team_probabilities.copy()
    # Ensure team column is uppercase for merge
    if 'TEAM' not in team_probs.columns and 'team' in team_probs.columns:
        team_probs = team_probs.rename(columns={'team': 'TEAM'})
    if bracket_path.exists():
        bracket = pd.read_csv(bracket_path)
        bracket_merge = bracket[["TEAM", "SEED", "REGION", "KEN_KADJ_EM", "KEN_KADJ_O", "KEN_KADJ_D"]].drop_duplicates()
        team_probs = team_probs.merge(
            bracket_merge, on="TEAM", how="left", suffixes=("", "_bracket")
        )
        # Only update SEED/REGION if the _bracket columns exist
        if "SEED_bracket" in team_probs.columns:
            team_probs["SEED"] = team_probs["SEED_bracket"].combine_first(team_probs.get("SEED"))
        if "REGION_bracket" in team_probs.columns:
            team_probs["REGION"] = team_probs["REGION_bracket"].combine_first(team_probs.get("REGION"))
        if "KEN_KADJ_EM" in team_probs.columns:
            team_probs["adj_em"] = team_probs["KEN_KADJ_EM"]
        if "KEN_KADJ_O" in team_probs.columns:
            team_probs["off_eff"] = team_probs["KEN_KADJ_O"]
        if "KEN_KADJ_D" in team_probs.columns:
            team_probs["def_eff"] = team_probs["KEN_KADJ_D"]
        team_probs = team_probs.drop(columns=[c for c in ["SEED_bracket", "REGION_bracket", "KEN_KADJ_EM", "KEN_KADJ_O", "KEN_KADJ_D"] if c in team_probs.columns])
    # Always ensure advanced stats columns exist
    for col in ["adj_em", "off_eff", "def_eff"]:
        if col not in team_probs.columns:
            team_probs[col] = 0.0
    team_probs.to_csv(output_dir / "team_simulation_probabilities.csv", index=False)
    sim_result.first_round_matchups.to_csv(output_dir / "first_round_matchups_with_probs.csv", index=False)

    summary = {
        "predicted_final_four": sim_result.final_four,
        "predicted_champion": sim_result.champion,
    }
    (output_dir / "prediction_summary.json").write_text(json.dumps(summary, indent=2))



def make_basic_charts(feature_importance: pd.DataFrame, team_probs: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not feature_importance.empty:
        top_imp = feature_importance.head(12).sort_values("importance_mean")
        plt.figure(figsize=(10, 6))
        plt.barh(top_imp["feature"], top_imp["importance_mean"])
        plt.xlabel("Permutation Importance")
        plt.ylabel("Feature")
        plt.title("Top Model Drivers")
        plt.tight_layout()
        plt.savefig(output_dir / "top_feature_importance.png", dpi=180)
        plt.close()

    if not team_probs.empty:
        top_title = team_probs.head(12).sort_values("CHAMP")
        plt.figure(figsize=(10, 6))
        plt.barh(top_title["TEAM"], top_title["CHAMP"])
        plt.xlabel("Championship Probability")
        plt.ylabel("Team")
        plt.title("2026 Title Probability")
        plt.tight_layout()
        plt.savefig(output_dir / "title_probability.png", dpi=180)
        plt.close()

        top_f4 = team_probs.head(12).sort_values("F4")
        plt.figure(figsize=(10, 6))
        plt.barh(top_f4["TEAM"], top_f4["F4"])
        plt.xlabel("Final Four Probability")
        plt.ylabel("Team")
        plt.title("2026 Final Four Probability")
        plt.tight_layout()
        plt.savefig(output_dir / "final_four_probability.png", dpi=180)
        plt.close()
