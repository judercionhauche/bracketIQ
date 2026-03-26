
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
SECRET_KEY = os.getenv('BRACKETIQ_SECRET_KEY', 'bracketiq-dev-secret')
LIVE_OUTPUTS_DIR = BASE_DIR / 'outputs' / 'live'
SAMPLE_OUTPUTS_DIR = BASE_DIR / 'outputs' / 'sample'
OUTPUTS_DIR = LIVE_OUTPUTS_DIR if any(LIVE_OUTPUTS_DIR.glob('*.csv')) else SAMPLE_OUTPUTS_DIR
DATA_DIR = BASE_DIR / 'data'
