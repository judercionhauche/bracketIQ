import os
import logging
from flask import Blueprint, request, jsonify
from app.services.data_service import DataService
import openai

explain_bp = Blueprint("explain", __name__)
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

data_service = DataService()

def sanitize_text(text):
    if not isinstance(text, str):
        return text
    replacements = {
        '\u2018': "'", '\u2019': "'", '\u201C': '"', '\u201D': '"',
        '\u2013': '-', '\u2014': '-', '\u2015': '-', '\u2012': '-',
        '\u2011': '-', '\u2010': '-', '\u2026': '...', '\u00A0': ' ',
        '\u02BC': "'", '\u2032': "'", '\u2033': '"',
        '\u201B': "'", '\u275C': '"', '\u275B': '"',
        '\uFF07': "'", '\uFF02': '"',
    }
    for orig, repl in replacements.items():
        text = text.replace(orig, repl)
    return text.encode("ascii", errors="ignore").decode("ascii")

@explain_bp.route("/explain", methods=["POST"])
def explain():
    data = request.get_json() or {}
    logger.debug(f"Received data: {data}")


    team = sanitize_text(data.get("team", ""))
    feature = sanitize_text(data.get("feature", ""))

    if not feature:
        return jsonify({"error": "No feature provided."}), 400

    # Feature display names mapping (should match model_insights.html)
    feature_display_names = {
        "SEED": "Seed",
        "adj_em": "Adjusted Efficiency Margin",
        "off_eff": "Offensive Efficiency",
        "def_eff": "Defensive Efficiency"
    }

    allowed_features = set(feature_display_names.keys())

    import numpy as np
    df = data_service.get_team_probabilities()

    if feature == "ALL":
        # Build a comprehensive explanation for all features
        team_row = df[df["team"].str.lower() == team.lower()]
        if team_row.empty:
            return jsonify({"error": f"No data found for team '{team}'."}), 400
        team_row = team_row.iloc[0]
        stat_contexts = []
        for f in ["SEED", "adj_em", "off_eff", "def_eff"]:
            if f not in df.columns:
                continue
            value = team_row[f]
            values = df[f].dropna().astype(float)
            mean = np.mean(values)
            median = np.median(values)
            min_val = np.min(values)
            max_val = np.max(values)
            rank = (values > value).sum() + 1
            total = len(values)
            percentile = 100.0 * (values < value).sum() / total
            top_teams = df.sort_values(f, ascending=False).head(5)[["team", f]]
            top_teams_str = "; ".join([f"{row['team']} ({row[f]:.2f})" for _, row in top_teams.iterrows()])
            stat_contexts.append(
                f"{feature_display_names.get(f, f)}: {value}\n"
                f"  Field mean: {mean:.2f}, median: {median:.2f}, min: {min_val:.2f}, max: {max_val:.2f}\n"
                f"  Rank: {rank} of {total} teams (percentile: {percentile:.1f}%)\n"
                f"  Top teams: {top_teams_str}"
            )
        stat_context = "\n\n".join(stat_contexts)
        prompt = sanitize_text(
            f"You are a sports analytics expert.\n"
            f"Below are statistics for the team '{team}' across all key features in the NCAA tournament.\n"
            f"{stat_context}\n"
            f"Use the statistics above to compare '{team}' to other teams. Explain in detail why this team is a strong or weak candidate to win, referencing the numbers and rankings provided. Be specific and analytical."
        )
    else:
        if feature not in allowed_features:
            return jsonify({"error": f"Feature '{feature}' is not available for explanation."}), 400
        feature_value = None
        stat_context = ""
        try:
            if feature in df.columns:
                team_row = df[df["team"].str.lower() == team.lower()]
                if not team_row.empty:
                    feature_value = team_row.iloc[0][feature]
                    values = df[feature].dropna().astype(float)
                    mean = np.mean(values)
                    median = np.median(values)
                    min_val = np.min(values)
                    max_val = np.max(values)
                    rank = (values > feature_value).sum() + 1
                    total = len(values)
                    percentile = 100.0 * (values < feature_value).sum() / total
                    top_teams = df.sort_values(feature, ascending=False).head(5)[["team", feature]]
                    top_teams_str = "; ".join([f"{row['team']} ({row[feature]:.2f})" for _, row in top_teams.iterrows()])
                    stat_context = (
                        f"\n{team}'s value for {feature}: {feature_value}\n"
                        f"Field mean: {mean:.2f}, median: {median:.2f}, min: {min_val:.2f}, max: {max_val:.2f}\n"
                        f"Rank: {rank} of {total} teams (percentile: {percentile:.1f}%)\n"
                        f"Top teams by {feature}: {top_teams_str}"
                    )
                else:
                    stat_context = f"\nNo data found for team '{team}'."
            else:
                stat_context = f"\nFeature '{feature}' not found in data."
        except Exception as e:
            logger.warning(f"Could not compute comparative stats: {e}")

        feature_name = feature_display_names.get(feature, feature)
        value_str = f" (value: {feature_value})" if feature_value is not None else ""
        prompt = sanitize_text(
            f"You are a sports analytics expert.\n"
            f"Below are statistics for the feature '{feature_name}'{value_str} for the team '{team}' and for all teams in the NCAA tournament.\n"
            f"{stat_context}\n"
            f"Use the statistics above to compare '{team}' to other teams. Explain in detail why this team is a strong or weak candidate to win, referencing the numbers and rankings provided. Be specific and analytical."
        )

    try:
        openai.api_key = os.getenv("OPENAI_API_KEY")
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful sports analytics assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.7
        )
        explanation = sanitize_text(response.choices[0].message.content.strip())
        return jsonify({"explanation": explanation, "feature": feature})
    except Exception as e:
        logger.error(f"OpenAI error: {e}")
        return jsonify({"error": f"OpenAI error: {str(e)}", "feature": feature}), 500