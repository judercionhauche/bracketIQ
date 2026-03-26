
from flask import Blueprint, render_template, make_response, current_app

from app.services.data_service import service

simulation_bp = Blueprint('simulation', __name__)


@simulation_bp.route('/simulation')
def simulation():
    # Log first few lines of the simulation CSV for diagnosis
    try:
        with open(service.outputs_dir + '/team_simulation_probabilities.csv', 'r') as f:
            lines = [next(f) for _ in range(5)]
            current_app.logger.info('First 5 lines of team_simulation_probabilities.csv: ' + ''.join(lines))
    except Exception as e:
        current_app.logger.warning(f'Could not read simulation CSV: {e}')
    table = service.get_comparison_table().to_dict(orient='records')
    upset_watch = service.get_upset_watch().to_dict(orient='records')
    first_round = service.get_first_round().to_dict(orient='records')
    resp = make_response(render_template('simulation_results.html', table=table, upset_watch=upset_watch, first_round=first_round))
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp


@simulation_bp.route('/bracket')
def bracket():
    board = service.get_bracket_board().to_dict(orient='records')
    return render_template('bracket.html', board=board)
