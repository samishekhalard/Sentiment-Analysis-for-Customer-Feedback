"""Main pipeline entry point for the Sentiment Analysis Platform.

Usage:
    python pipeline.py --run-all
    python pipeline.py --step preprocess
    python pipeline.py --step train
    python pipeline.py --step evaluate
    python pipeline.py --step report
"""

import argparse
import time

from src.config.logging_config import setup_logging

logger = setup_logging("pipeline")


def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis Pipeline")
    parser.add_argument(
        "--step",
        choices=["preprocess", "train", "evaluate", "report"],
        help="Run a specific pipeline step",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run the complete pipeline end-to-end",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to input CSV (default: data/raw/customer_reviews.csv)",
    )
    args = parser.parse_args()

    if not args.run_all and not args.step:
        parser.print_help()
        return

    steps = (
        ["preprocess", "train", "evaluate", "report"]
        if args.run_all
        else [args.step]
    )
    pipeline_results = {}
    total_start = time.time()

    for step in steps:
        logger.info(f"{'='*60}")
        logger.info(f"STEP: {step.upper()}")
        logger.info(f"{'='*60}")
        step_start = time.time()

        if step == "preprocess":
            from src.pipeline.preprocess import run
            result = run(data_path=args.data_path)
        elif step == "train":
            from src.pipeline.train import run
            result = run()
        elif step == "evaluate":
            from src.pipeline.evaluate import run
            result = run()
        elif step == "report":
            from src.pipeline.report import run
            result = run(pipeline_results)

        pipeline_results[step] = result
        elapsed = time.time() - step_start
        logger.info(f"Step '{step}' completed in {elapsed:.1f}s")

    total_time = time.time() - total_start
    logger.info(f"\n{'='*60}")
    logger.info(f"PIPELINE COMPLETE in {total_time:.1f}s")
    logger.info(f"{'='*60}")

    if "train" in pipeline_results:
        train_info = pipeline_results["train"]
        logger.info(f"Best model: {train_info['best_model']} (F1={train_info['best_f1']:.4f})")


if __name__ == "__main__":
    main()
