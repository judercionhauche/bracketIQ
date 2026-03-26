
from flask import Flask
from config import SECRET_KEY
from app.routes.main import main_bp
from app.routes.teams import teams_bp
from app.routes.models import models_bp

from app.routes.simulation import simulation_bp
from app.routes.explain import explain_bp


def create_app() -> Flask:
    app = Flask(__name__, template_folder='app/templates', static_folder='app/static')
    app.config['SECRET_KEY'] = SECRET_KEY
    app.register_blueprint(main_bp)
    app.register_blueprint(teams_bp)
    app.register_blueprint(models_bp)
    app.register_blueprint(simulation_bp)
    app.register_blueprint(explain_bp)
    # Register new controller API blueprint
    from app.routes.controller import controller_bp
    app.register_blueprint(controller_bp)

    # Route to render controller.html
    @app.route('/controller.html')
    def controller_page():
        from flask import render_template
        return render_template('controller.html')

    return app


app = create_app()

if __name__ == '__main__':
    # Change the port here to your desired port (e.g., 8080)
    app.run(debug=True, host='0.0.0.0', port=5050)
