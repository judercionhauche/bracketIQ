
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

from app.services.data_service import service


def _style(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig


def title_odds_chart() -> str:
    df = service.get_team_probabilities().sort_values('title_prob', ascending=False).head(10)
    fig = px.bar(df, x='team', y='title_prob', title='Top Championship Probabilities')
    _style(fig)
    fig.update_yaxes(tickformat='.0%')
    return fig.to_html(full_html=False, include_plotlyjs='cdn')


def final_four_chart() -> str:
    df = service.get_team_probabilities().sort_values('final4_prob', ascending=False).head(10)
    fig = px.bar(df, x='team', y='final4_prob', title='Final Four Probability')
    _style(fig)
    fig.update_yaxes(tickformat='.0%')
    return fig.to_html(full_html=False, include_plotlyjs=False)


def feature_importance_chart() -> str:
    df = service.get_feature_importance().sort_values('importance', ascending=True).head(15)
    fig = px.bar(df, x='importance', y='feature', orientation='h', title='Feature Importance')
    _style(fig)
    return fig.to_html(full_html=False, include_plotlyjs=False)


def model_metrics_chart() -> str:
    df = service.get_model_metrics().copy()
    fig = px.line(df, x='validation_year', y='auc', color='model', markers=True, title='Validation AUC by Year')
    _style(fig)
    return fig.to_html(full_html=False, include_plotlyjs=False)


def team_radar_chart(team_record: dict) -> str:
    labels = team_record['radar']['labels']
    values = team_record['radar']['values']
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=values, theta=labels, fill='toself', name=team_record['team']))
    _style(fig)
    fig.update_layout(title=f"{team_record['team']} Team Shape")
    return fig.to_html(full_html=False, include_plotlyjs='cdn')
