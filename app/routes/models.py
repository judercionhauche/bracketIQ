from flask import Blueprint, render_template

from app.services.chart_service import feature_importance_chart, model_metrics_chart
from app.services.data_service import service

models_bp = Blueprint('models', __name__, url_prefix='/model-insights')


@models_bp.route('/')
def model_insights():
    metrics = service.get_model_metrics().to_dict(orient='records')
    features = service.get_feature_importance().sort_values('importance', ascending=False).to_dict(orient='records')
    return render_template(
        'model_insights.html',
        metrics=metrics,
        features=features,
        feature_importance_chart=feature_importance_chart(),
        model_metrics_chart=model_metrics_chart(),
    )
