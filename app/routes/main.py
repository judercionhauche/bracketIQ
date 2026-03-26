

from flask import Blueprint, render_template, make_response, current_app

from app.services.chart_service import title_odds_chart, final_four_chart
from app.services.data_service import service


main_bp = Blueprint('main', __name__)

@main_bp.route('/controller')
def controller_page():
    return render_template('controller.html')

@main_bp.route('/presentation')
def presentation_mode():
    cards = service.get_dashboard_cards()
    return render_template('presentation_mode.html', cards=cards)


@main_bp.route('/')
def dashboard():
    # Log first few lines of the simulation CSV for diagnosis
    try:
        with open(service.outputs_dir + '/team_simulation_probabilities.csv', 'r') as f:
            lines = [next(f) for _ in range(5)]
            current_app.logger.info('First 5 lines of team_simulation_probabilities.csv: ' + ''.join(lines))
    except Exception as e:
        current_app.logger.warning(f'Could not read simulation CSV: {e}')
    cards = service.get_dashboard_cards()
    top_final_four = service.get_top_final_four().to_dict(orient='records')
    comparison = service.get_comparison_table().head(8).to_dict(orient='records')
    resp = make_response(render_template(
        'dashboard.html',
        cards=cards,
        top_final_four=top_final_four,
        comparison=comparison,
        title_odds_chart=title_odds_chart(),
        final_four_chart=final_four_chart(),
    ))
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp
