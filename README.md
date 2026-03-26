
# BracketIQ

BracketIQ is a Flask-based March Madness analytics app merged with a full Python modeling pipeline.

## What is inside
- `app/` Flask MVC-style frontend
- `src/` data wrangling, feature engineering, modeling, and tournament simulation modules
- `pipeline_main.py` full end-to-end batch pipeline
- `scripts/build_live_outputs.py` one-command rebuild for the latest Kaggle data
- `outputs/sample/` bundled demo outputs so the app runs immediately
- `outputs/live/` where fresh outputs are written when you rerun the pipeline

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000`

## Rebuild with Kaggle data
Put the Kaggle archive somewhere on your machine, then run:
```bash
python scripts/build_live_outputs.py --data-path /path/to/data.zip --output-dir outputs/live --n-sims 5000
```
Then reload the app. It will automatically prefer `outputs/live/` over the bundled sample outputs.

## Suggested presentation flow
1. Dashboard for your headline pick
2. Team Profile pages for the top contenders
3. Model Insights to justify feature importance and validation quality
4. Simulation Room for probabilities and uncertainty
5. Bracket Board for a fast region-by-region walkthrough
