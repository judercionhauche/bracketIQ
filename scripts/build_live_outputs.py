
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
import pandas as pd

from src.feature_engineering import build_datasets
from src.modeling import fit_final_models, save_model_outputs
from src.reporting import save_seed_summary, save_simulation_outputs, make_basic_charts
from src.simulation import infer_2026_bracket_slots, simulate_tournament


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build live BracketIQ outputs from Kaggle data')
    parser.add_argument('--data-path', required=True, help='Path to data.zip or extracted CSV folder')
    parser.add_argument('--output-dir', default='outputs/live', help='Where to write BracketIQ outputs')
    parser.add_argument('--train-end-year', type=int, default=2025)
    parser.add_argument('--target-year', type=int, default=2026)
    parser.add_argument('--n-sims', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=None, help='Random seed for simulation (default: random)')
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings('ignore')
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_datasets(args.data_path, train_end_year=args.train_end_year, target_year=args.target_year)
    bundle.team_master.to_csv(output_dir / 'team_master.csv', index=False)
    bundle.historical_games.to_csv(output_dir / 'historical_games.csv', index=False)
    pd.DataFrame({'feature': bundle.feature_columns}).to_csv(output_dir / 'feature_list.csv', index=False)

    trained = fit_final_models(bundle.historical_games, bundle.feature_columns)
    save_model_outputs(trained, output_dir)
    save_seed_summary(bundle.team_master[bundle.team_master['YEAR'] <= args.train_end_year], output_dir)

    bracket_slots = infer_2026_bracket_slots(bundle.target_bracket)
    bracket_slots.to_csv(output_dir / 'target_bracket_slots.csv', index=False)

    import time
    try:
        # Use provided seed or generate one from current time for randomness
        sim_seed = args.seed if args.seed is not None else int(time.time() * 1000) % (2**32 - 1)
        print(f"[INFO] Using simulation seed: {sim_seed}")
        sim_result = simulate_tournament(bracket_slots, bundle.team_master, trained, n_sims=args.n_sims, seed=sim_seed)
        save_simulation_outputs(sim_result, output_dir)
        make_basic_charts(trained.feature_importance, sim_result.team_probabilities, output_dir)
    except Exception as exc:
        # Keep the rest of the pipeline usable even if the simulation needs a quick manual tweak.
        (output_dir / 'simulation_warning.txt').write_text(str(exc))


if __name__ == '__main__':
    main()
