from flask import Blueprint, abort, render_template

from app.services.chart_service import team_radar_chart
from app.services.data_service import service

teams_bp = Blueprint('teams', __name__, url_prefix='/teams')


@teams_bp.route('/<slug>')
def team_profile(slug: str):
    record = service.get_team_by_slug(slug)
    if record is None:
        abort(404)
    return render_template('team_profile.html', team=record, radar_chart=team_radar_chart(record))
