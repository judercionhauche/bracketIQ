
# BracketIQ

BracketIQ is a Flask-based March Madness analytics app merged with a full Python modeling pipeline.

## What is inside
- `app/` Flask MVC-style frontend
- `src/` data wrangling, feature engineering, modeling, and tournament simulation modules
- `pipeline_main.py` full end-to-end batch pipeline
- `scripts/build_live_outputs.py` one-command rebuild for the latest Kaggle data
- `outputs/sample/` bundled demo outputs so the app runs immediately
- `outputs/live/` where fresh outputs are written when you rerun the pipeline
