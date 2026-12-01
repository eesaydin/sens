#!/usr/bin/env python3
"""Command-line interface for the SENS (Spatiotemporal Earthquake Neural Suite) Marmara earthquake forecasting experiments.

Commands are grouped by research line:
  * ``*-v2`` and ``fetch-eval-catalog``: causal AFAD classifier baselines (src/forecasting)
  * ``*-v3``: fault-aware ETAS pipeline (src/fault_forecasting)
  * everything else: the original LSTM/ConvLSTM line, kept for comparison (src/legacy)

The tidal-triggering study runs as a module: ``python -m src.tidal.run``.
None of these commands is an earthquake warning system.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="SENS (Spatiotemporal Earthquake Neural Suite): reproducible earthquake forecasting experiments for the Marmara region (research only, not a warning system)."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    new_train = subparsers.add_parser(
        "train-v2", help="Train causal challengers and compare preserved legacy models"
    )
    new_train.add_argument(
        "--catalog", type=str, default=None, help="Catalog CSV; defaults to the master catalog"
    )
    new_train.add_argument(
        "--output", type=str, default=None, help="New experiment directory (must not exist)"
    )
    new_predict = subparsers.add_parser(
        "predict-v2", help="Use a versioned challenger with explicit observation coverage"
    )
    new_predict.add_argument("--run", required=True, help="Completed experiment directory")
    new_predict.add_argument("--date", required=True, help="Forecast reference date, YYYY-MM-DD")
    new_predict.add_argument(
        "--complete-through",
        required=True,
        help="Catalog complete before this exclusive date, YYYY-MM-DD",
    )
    new_predict.add_argument(
        "--catalog", type=str, default=None, help="Catalog CSV; defaults to the master catalog"
    )
    fetch_new = subparsers.add_parser(
        "fetch-eval-catalog",
        help="Download a separate AFAD evaluation catalog with coverage records",
    )
    fetch_new.add_argument("--start", required=True)
    fetch_new.add_argument("--end", required=True, help="Exclusive date")
    fetch_new.add_argument("--output", required=True, help="New directory; must not exist")
    fetch_new.add_argument(
        "--resume",
        action="store_true",
        help="Resume a download from saved successful query responses",
    )
    forward_new = subparsers.add_parser(
        "evaluate-v2", help="Evaluate frozen models on an additional catalog without fitting"
    )
    forward_new.add_argument("--run", required=True)
    forward_new.add_argument("--catalog", required=True)
    forward_new.add_argument("--start", default="2026-04-01")
    forward_new.add_argument("--end", default="2026-09-01", help="Exclusive observation end")
    forward_new.add_argument(
        "--previously-inspected",
        action="store_true",
        help="Mark a reused research evaluation period",
    )

    V3_HELP = {
        "prepare-v3": "Fault-aware ETAS: download/verify sources and build an immutable data snapshot",
        "train-v3": "Fault-aware ETAS: fit yearly folds and compare against baselines",
        "evaluate-v3": "Fault-aware ETAS: score a completed run",
        "predict-v3": "Fault-aware ETAS: issue a retrospective or timestamped prospective forecast",
        "report-v3": "Fault-aware ETAS: write the offline HTML/Markdown report for a run",
    }
    for command in ["prepare-v3", "train-v3", "evaluate-v3", "predict-v3", "report-v3"]:
        v3 = subparsers.add_parser(command, help=V3_HELP[command])
        if command == "prepare-v3":
            v3.add_argument("--output", default=None)
            v3.add_argument("--offline", action="store_true")
            v3.add_argument(
                "--refresh-afad",
                action="store_true",
                help="Append a new, timestamped public AFAD snapshot",
            )
        elif command == "train-v3":
            v3.add_argument("--prepared", default=None)
            v3.add_argument("--output", default=None)
            v3.add_argument("--simulations", type=int, default=None)
            v3.add_argument("--years", type=int, nargs="+", default=None)
        else:
            v3.add_argument("--run", required=True)
            if command == "predict-v3":
                v3.add_argument("--date", required=True)
                v3.add_argument("--prepared", default=None)
                v3.add_argument("--simulations", type=int, default=4096)
                v3.add_argument(
                    "--mode",
                    choices=["retrospective_reconstruction", "prospective"],
                    default="retrospective_reconstruction",
                )
            if command == "report-v3":
                v3.add_argument("--output", default=None)

    # 1. Prediction Commands
    predict_parser = subparsers.add_parser(
        "predict",
        help="[legacy] Execute 7-day regional earthquake probability prediction (1D Stacked LSTM)",
    )
    predict_parser.add_argument(
        "--threshold", type=float, default=0.60, help="Alert threshold probability (Default: 0.60)"
    )

    grid_predict_parser = subparsers.add_parser(
        "predict-grid",
        help="[legacy] Execute 2D spatial grid cell risk prediction (ConvLSTM Spatio-Temporal Model)",
    )
    grid_predict_parser.add_argument(
        "--threshold", type=float, default=0.40, help="Grid cell alert threshold (Default: 0.40)"
    )

    # 2. Interactive Map
    map_parser = subparsers.add_parser(
        "map", help="[legacy] Generate interactive dark-matter seismic heatmap (HTML)"
    )
    map_parser.add_argument(
        "--days", type=int, default=30, help="Number of past days to visualize (Default: 30)"
    )
    map_parser.add_argument(
        "--open", action="store_true", help="Automatically open map in default browser"
    )

    # 3. Analysis & Backtesting
    backtest_parser = subparsers.add_parser(
        "backtest",
        help="[legacy] Run historical hindcasting simulation on past major earthquake events",
    )
    backtest_parser.add_argument(
        "--scenario",
        choices=["april2025", "balikesir"],
        default=None,
        help="Historical scenario to test (april2025 or balikesir)",
    )
    backtest_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Custom prediction reference date (YYYY-MM-DD) to test forward validation",
    )
    backtest_parser.add_argument(
        "--weeks-ago",
        type=int,
        default=None,
        help="Number of weeks ago to test forward validation (e.g., 2)",
    )

    subparsers.add_parser(
        "analyze-data",
        help="[legacy] Perform exploratory data analysis and class imbalance check on grid dataset",
    )

    # 4. Data Preprocessing
    subparsers.add_parser(
        "preprocess-lstm",
        help="[legacy] Process master dataset into 7-feature sequences for LSTM training",
    )
    subparsers.add_parser(
        "preprocess-grid",
        help="[legacy] Process master dataset into 2D/3D tensors for ConvLSTM training",
    )

    # 5. Model Training
    lstm_parser = subparsers.add_parser(
        "train-lstm", help="[legacy] Train the regional 1D LSTM model"
    )
    lstm_parser.add_argument("--epochs", type=int, default=60, help="Epoch count (Default: 60)")
    lstm_parser.add_argument("--batch-size", type=int, default=32, help="Batch size (Default: 32)")

    conv_parser = subparsers.add_parser(
        "train-convlstm",
        help="[legacy] Train the 2D ConvLSTM model with Focal Loss or Tversky Loss",
    )
    conv_parser.add_argument("--epochs", type=int, default=30, help="Epoch count (Default: 30)")
    conv_parser.add_argument("--batch-size", type=int, default=32, help="Batch size (Default: 32)")
    conv_parser.add_argument(
        "--loss",
        choices=["focal", "tversky"],
        default="focal",
        help="Loss function (Default: focal)",
    )

    # 6. Data Management
    subparsers.add_parser(
        "merge-data",
        help="[legacy] Merge annual CSV files from data/raw/yearly into marmara_master.csv",
    )

    crawl_parser = subparsers.add_parser(
        "crawl", help="[legacy] Crawl historical seismic records from the Kandilli Observatory API"
    )
    crawl_parser.add_argument(
        "--start-year", type=int, default=2004, help="Start year (Default: 2004)"
    )
    crawl_parser.add_argument("--end-year", type=int, default=2026, help="End year (Default: 2026)")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command.endswith("-v3"):
        from src.fault_forecasting.cli import dispatch

        dispatch(args)

    elif args.command == "fetch-eval-catalog":
        from src.forecasting.afad import fetch_catalog

        fetch_catalog(args.start, args.end, args.output, resume=args.resume)

    elif args.command == "evaluate-v2":
        from src.forecasting.forward import evaluate_forward

        evaluate_forward(
            args.run,
            args.catalog,
            args.start,
            args.end,
            previously_inspected=args.previously_inspected,
        )

    elif args.command in ("train-v2", "predict-v2"):
        from src.config import MASTER_DATASET_PATH

        catalog = args.catalog or MASTER_DATASET_PATH
        if args.command == "train-v2":
            from src.forecasting.train import train_experiment

            train_experiment(catalog=catalog, output=args.output)
        else:
            from src.forecasting.predict import predict_experiment

            predict_experiment(args.run, args.date, args.complete_through, catalog=args.catalog)

    elif args.command == "predict":
        from src.legacy.inference.predict_lstm import run_lstm_prediction

        run_lstm_prediction(threshold=args.threshold)

    elif args.command == "predict-grid":
        from src.legacy.inference.predict_grid import run_grid_prediction

        run_grid_prediction(threshold=args.threshold)

    elif args.command == "map":
        from src.legacy.visualization.heatmap import generate_heatmap

        generate_heatmap(days=args.days, open_browser=args.open)

    elif args.command == "backtest":
        from datetime import datetime, timedelta

        if args.date or args.weeks_ago is not None:
            from src.legacy.analysis.backtest import run_forward_validation

            if args.date:
                ref_date = datetime.strptime(args.date, "%Y-%m-%d")
            else:
                ref_date = datetime.now() - timedelta(weeks=args.weeks_ago)
            run_forward_validation(prediction_date=ref_date)
        elif args.scenario == "balikesir":
            from src.legacy.analysis.backtest_balikesir import run_balikesir_hindcast

            run_balikesir_hindcast()
        else:
            from src.legacy.analysis.backtest import run_hindcast_simulation

            run_hindcast_simulation()

    elif args.command == "analyze-data":
        from src.legacy.analysis.data_eda import analyze_grid_dataset

        analyze_grid_dataset()

    elif args.command == "preprocess-lstm":
        from src.legacy.data.preprocess_lstm import preprocess_lstm_dataset

        preprocess_lstm_dataset()

    elif args.command == "preprocess-grid":
        from src.legacy.data.preprocess_grid import preprocess_grid_dataset

        preprocess_grid_dataset()

    elif args.command == "train-lstm":
        from src.legacy.models.lstm import train_lstm_model

        train_lstm_model(epochs=args.epochs, batch_size=args.batch_size)

    elif args.command == "train-convlstm":
        from src.legacy.models.convlstm import train_convlstm_model

        train_convlstm_model(epochs=args.epochs, batch_size=args.batch_size, loss_type=args.loss)

    elif args.command == "merge-data":
        from src.legacy.data.merger import merge_annual_datasets

        merge_annual_datasets()

    elif args.command == "crawl":
        from src.legacy.data.crawler import crawl_historical_data

        crawl_historical_data(start_year=args.start_year, end_year=args.end_year)


if __name__ == "__main__":
    main()
