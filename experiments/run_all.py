"""
Master script to run all benchmark experiments.
Coordinates baseline, foundation, and cold-start experiments.
"""

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def run_command(cmd: list, description: str) -> bool:
    """Run a command and log output."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Running: {description}")
    logger.info(f"Command: {' '.join(cmd)}")
    logger.info(f"{'='*60}\n")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).parent.parent,
            capture_output=False,
            text=True
        )
        return result.returncode == 0
    except Exception as e:
        logger.error(f"Command failed: {e}")
        return False


def run_all_experiments(
    datasets: list = None,
    num_runs: int = 5,
    skip_baselines: bool = False,
    skip_foundation: bool = False,
    skip_coldstart: bool = False
):
    """
    Run the complete benchmark suite.
    
    Args:
        datasets: List of datasets to test
        num_runs: Number of evaluation runs per experiment
        skip_baselines: Skip baseline experiments
        skip_foundation: Skip foundation model experiments
        skip_coldstart: Skip cold-start experiments
    """
    if datasets is None:
        datasets = ["etth1"]  # Start with just ETTh1
    
    python = sys.executable
    experiments_dir = Path(__file__).parent
    
    success_count = 0
    fail_count = 0
    
    for dataset in datasets:
        logger.info(f"\n{'#'*60}")
        logger.info(f"# DATASET: {dataset.upper()}")
        logger.info(f"{'#'*60}")
        
        # 1. Baseline experiments
        if not skip_baselines:
            cmd = [
                python, str(experiments_dir / "run_baselines.py"),
                "--model", "all",
                "--dataset", dataset,
                "--runs", str(num_runs)
            ]
            if run_command(cmd, f"Baselines on {dataset}"):
                success_count += 1
            else:
                fail_count += 1
        
        # 2. Foundation model experiments
        if not skip_foundation:
            # Chronos variants
            for size in ["tiny", "mini", "small"]:
                cmd = [
                    python, str(experiments_dir / "run_foundation.py"),
                    "--model", "chronos",
                    "--size", size,
                    "--dataset", dataset,
                    "--runs", str(num_runs)
                ]
                if run_command(cmd, f"Chronos-{size} on {dataset}"):
                    success_count += 1
                else:
                    fail_count += 1
            
            # Moirai-Small
            cmd = [
                python, str(experiments_dir / "run_foundation.py"),
                "--model", "moirai",
                "--size", "small",
                "--dataset", dataset,
                "--runs", str(num_runs)
            ]
            if run_command(cmd, f"Moirai-Small on {dataset}"):
                success_count += 1
            else:
                fail_count += 1
            
            # TimesFM with quantization
            cmd = [
                python, str(experiments_dir / "run_foundation.py"),
                "--model", "timesfm",
                "--size", "200m",
                "--dataset", dataset,
                "--runs", str(num_runs),
                "--quantize"
            ]
            if run_command(cmd, f"TimesFM-4bit on {dataset}"):
                success_count += 1
            else:
                fail_count += 1
        
        # 3. Cold-start experiments
        if not skip_coldstart:
            cmd = [
                python, str(experiments_dir / "run_coldstart.py"),
                "--model", "all",
                "--dataset", dataset,
                "--runs", str(num_runs)
            ]
            if run_command(cmd, f"Cold-start on {dataset}"):
                success_count += 1
            else:
                fail_count += 1
    
    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("EXPERIMENT SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Total: {success_count + fail_count}")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    
    return fail_count == 0


def main():
    parser = argparse.ArgumentParser(description="Run all benchmark experiments")
    parser.add_argument("--datasets", type=str, nargs="+",
                       default=["etth1"],
                       help="Datasets to test")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of runs per experiment")
    parser.add_argument("--skip-baselines", action="store_true",
                       help="Skip baseline experiments")
    parser.add_argument("--skip-foundation", action="store_true",
                       help="Skip foundation model experiments")
    parser.add_argument("--skip-coldstart", action="store_true",
                       help="Skip cold-start experiments")
    parser.add_argument("--quick", action="store_true",
                       help="Quick mode: 1 run, 1 dataset, skip coldstart")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    if args.quick:
        logger.info("QUICK MODE: Minimal experiments for testing")
        success = run_all_experiments(
            datasets=["etth1"],
            num_runs=1,
            skip_coldstart=True
        )
    else:
        success = run_all_experiments(
            datasets=args.datasets,
            num_runs=args.runs,
            skip_baselines=args.skip_baselines,
            skip_foundation=args.skip_foundation,
            skip_coldstart=args.skip_coldstart
        )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
