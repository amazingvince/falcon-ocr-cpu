"""Command-line arguments for offline crossover comparisons."""
import argparse
from pathlib import Path


def comparison_parser(description, *, cpu_execution):
    """Declare the arguments in help order, including the CPU receipt when required."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    if cpu_execution:
        parser.add_argument("--cpu-execution", type=Path, required=True)
        parser.add_argument("--cpu-execution-sha256", required=True)
    parser.add_argument("--gpu-report", type=Path, required=True)
    parser.add_argument("--gpu-report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-reviewed-plan", action="store_true")
    return parser
