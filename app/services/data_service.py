import os
import pandas as pd

class DataService:
    # ...existing methods...

    def get_bracket_board(self) -> pd.DataFrame:
        df = self.get_team_probabilities().copy()
        if df.empty:
            return df
        return df.sort_values(
            ["region", "seed", "title_prob"],
            ascending=[True, True, False]
        ).reset_index(drop=True)
    def __init__(self, outputs_dir=None):
        base_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        live_dir = os.path.join(base_dir, "outputs", "live")
        # Always use outputs/live for live data
        self.outputs_dir = live_dir

    def _safe_read_csv(self, filename: str) -> pd.DataFrame:
        path = os.path.join(self.outputs_dir, filename)
        if not os.path.exists(path):
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()

    # ===============================
    # CORE DATA
    # ===============================


    def get_team_probabilities(self) -> pd.DataFrame:
        df = self._safe_read_csv("team_simulation_probabilities.csv")

        if df.empty:
            return pd.DataFrame(
                columns=[
                    "team", "seed", "region",
                    "round32_prob", "sweet16_prob",
                    "elite8_prob", "final4_prob",
                    "final_prob", "title_prob"
                ]
            )

        rename_map = {
            "TEAM": "team",
            "SEED": "seed",
            "REGION": "region",
            "R32": "round32_prob",
            "S16": "sweet16_prob",
            "E8": "elite8_prob",
            "F4": "final4_prob",
            "F2": "final_prob",
            "CHAMP": "title_prob",
        }

        df = df.rename(columns=rename_map)

        # Fill missing columns
        defaults = {
            "seed": 99,
            "region": "Unknown",
            "round32_prob": 0.0,
            "sweet16_prob": 0.0,
            "elite8_prob": 0.0,
            "final4_prob": 0.0,
            "final_prob": 0.0,
            "title_prob": 0.0,
        }
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default

        # Backfill seed/region from target_bracket_slots.csv if missing or default
        needs_backfill = (df["seed"].isna() | (df["seed"] == 99)) | (df["region"].isna() | (df["region"] == "Unknown"))
        if needs_backfill.any():
            bracket = self._safe_read_csv("target_bracket_slots.csv")
            if not bracket.empty:
                bracket_lookup = bracket[["TEAM", "SEED", "REGION"]].drop_duplicates()
                df = df.merge(bracket_lookup, left_on="team", right_on="TEAM", how="left", suffixes=("", "_bracket"))
                # Use bracket values if missing/default
                df["seed"] = df["seed"].where(~(df["seed"].isna() | (df["seed"] == 99)), df["SEED"])
                df["region"] = df["region"].where(~(df["region"].isna() | (df["region"] == "Unknown")), df["REGION"])
                df = df.drop(columns=[c for c in ["TEAM", "SEED", "REGION"] if c in df.columns])

        return df.sort_values("title_prob", ascending=False).reset_index(drop=True)

    # ===============================
    # DASHBOARD DATA
    # ===============================

    def get_dashboard_cards(self):
        df = self.get_team_probabilities()

        if df.empty:
            return {
                "predicted_champion": "N/A",
                "final_four_favorite": "N/A",
                "champion_probability": 0.0,
                "upset_alert": "N/A",
                "field_size": 0,
            }

        champion_row = df.iloc[0]
        final_four_row = df.sort_values("final4_prob", ascending=False).iloc[0]

        upset_watch = self.get_upset_watch(n=1)
        upset_alert = (
            upset_watch.iloc[0]["team"]
            if not upset_watch.empty else "N/A"
        )

        return {
            "predicted_champion": champion_row["team"],
            "final_four_favorite": final_four_row["team"],
            "champion_probability": champion_row["title_prob"],
            "upset_alert": upset_alert,
            "field_size": len(df),
        }

    # ===============================
    # ANALYTICS
    # ===============================

    def get_top_title_contenders(self, n=10):
        return self.get_team_probabilities().head(n)

    def get_top_final_four(self, n=10):
        df = self.get_team_probabilities()
        df = df.sort_values("final4_prob", ascending=False).head(n).copy()
        # Map team names to logo filenames (must match files in static/img)
        logo_map = {
            "Arizona": "Arizona.png",
            "Arkansas": "Arkansas.png",
            "Duke": "Duke.jpg",
            "Florida": "Florida.webp",
            "Houston": "Houston.svg",
            "Illinois": "Illinois.png",
            "Iowa St.": "Iowa_State.svg",
            "Michigan": "Michigan.svg.png",
            "Michigan West": "Western_michigan_bronco_logo.png",
            "Michigan St.": "Western_michigan_bronco_logo.png",
            "Purdue": "Purdue.png",
            # Add more mappings as needed
        }
        def get_logo(team):
            # Try direct match, then fallback to team with spaces replaced
            if team in logo_map:
                return logo_map[team]
            t = team.replace(" ", "_").replace(".", "").replace("&", "and")
            for ext in [".png", ".jpg", ".webp", ".svg"]:
                fname = f"{t}{ext}"
                if os.path.exists(os.path.join(os.path.dirname(__file__), "../static/img/", fname)):
                    return fname
            return ""
        df["logo_filename"] = df["team"].apply(get_logo)
        return df

    def get_upset_watch(self, n=8):
        df = self.get_team_probabilities()
        if df.empty:
            return df

        return df[df["title_prob"] < 0.05] \
            .sort_values("round32_prob", ascending=False) \
            .head(n)

    # ===============================
    # EXTRA DATA
    # ===============================

    def get_first_round(self):
        df = self._safe_read_csv("first_round_matchups_with_probs.csv")
        if df.empty:
            return df

        keep = [
            "REGION", "TEAM_A", "SEED_A",
            "TEAM_B", "SEED_B",
            "TEAM_A_WIN_PROB", "TEAM_B_WIN_PROB"
        ]
        return df[keep]

    def get_feature_importance(self):
        df = self._safe_read_csv("feature_importance.csv")
        if df.empty:
            return df

        df = df.rename(columns={"importance_mean": "importance"})
        return df[["feature", "importance"]]

    def get_model_metrics(self):
        df = self._safe_read_csv("model_metrics_by_year.csv")
        if df.empty:
            return df

        return df.rename(columns={
            "year": "validation_year",
            "brier": "brier_score"
        })

    def get_comparison_table(self, n=8):
        df = self.get_team_probabilities()

        for col in ["adj_em", "off_eff", "def_eff"]:
            if col not in df.columns:
                df[col] = 0.0

        return df.sort_values("title_prob", ascending=False).head(n)

    # ===============================
    # TEAM LOOKUPS
    # ===============================

    def get_team_profile(self, team_name):
        df = self.get_team_probabilities()

        if df.empty:
            return None

        match = df[df["team"].str.lower() == team_name.lower()]
        return match.iloc[0].to_dict() if not match.empty else None


    def get_team_by_slug(self, slug):
        df = self.get_team_probabilities()
        if df.empty:
            return None
        df["slug"] = df["team"].str.lower().str.replace(" ", "-")
        match = df[df["slug"] == slug]
        if match.empty:
            return None
        record = match.iloc[0].to_dict()

        # --- RADAR CHART DATA ---
        # Merge advanced stats from target_bracket_slots.csv
        bracket = self._safe_read_csv("target_bracket_slots.csv")
        radar_labels = [
            "AdjEM", "Off Eff", "Def Eff", "SOS", "WAB", "Exp", "Q1 Wins", "eFG%", "TOV%"
        ]
        radar_keys = [
            "KEN_KADJ_EM", "KEN_KADJ_O", "KEN_KADJ_D", "KEN_BARTHAG", "KEN_WAB", "KEN_EXP", "RES_Q1_W", "KEN_EFG_PCT", "KEN_TOV_PCT"
        ]
        radar_values = []
        if not bracket.empty:
            b_row = bracket[bracket["TEAM"].str.lower() == record["team"].lower()]
            if not b_row.empty:
                b_row = b_row.iloc[0]
                for k in radar_keys:
                    v = b_row[k] if k in b_row else 0.0
                    try:
                        v = float(v)
                    except Exception:
                        v = 0.0
                    radar_values.append(v)
                # Also add these to record for template
                record["adj_em"] = float(b_row["KEN_KADJ_EM"]) if "KEN_KADJ_EM" in b_row else 0.0
                record["off_eff"] = float(b_row["KEN_KADJ_O"]) if "KEN_KADJ_O" in b_row else 0.0
                record["def_eff"] = float(b_row["KEN_KADJ_D"]) if "KEN_KADJ_D" in b_row else 0.0
                record["sos"] = float(b_row["KEN_BARTHAG"]) if "KEN_BARTHAG" in b_row else 0.0
                record["wab"] = float(b_row["KEN_WAB"]) if "KEN_WAB" in b_row else 0.0
                record["experience"] = float(b_row["KEN_EXP"]) if "KEN_EXP" in b_row else 0.0
                record["q1_wins"] = int(b_row["RES_Q1_W"]) if "RES_Q1_W" in b_row else 0
                record["efg_pct"] = float(b_row["KEN_EFG_PCT"]) if "KEN_EFG_PCT" in b_row else 0.0
                record["turnover_pct"] = float(b_row["KEN_TOV_PCT"]) if "KEN_TOV_PCT" in b_row else 0.0
        if radar_values:
            record["radar"] = {"labels": radar_labels, "values": radar_values}
        else:
            # fallback: zeros
            record["radar"] = {"labels": radar_labels, "values": [0.0]*len(radar_labels)}
        return record


# Singleton
service = DataService()