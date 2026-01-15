"""
Main entry point for the SPDX classifier CLI.

Usage:
    python -m spdx_classifier predict [options]
"""

import sys
import argparse

from src.config import MODEL_VERSION


def main():
    """Main entry point for spdx_classifier CLI."""
    parser = argparse.ArgumentParser(
        prog="spdx_classifier",
        description="SPDX License Classifier - Identify software licenses",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Add 'predict' subcommand
    predict_parser = subparsers.add_parser(
        "predict",
        help="Classify license texts",
    )
    predict_parser.add_argument(
        "--file", "-f",
        help="Path to a single license file to classify",
    )
    predict_parser.add_argument(
        "--text", "-t",
        help="License text as a string to classify",
    )
    predict_parser.add_argument(
        "--dir", "-d",
        help="Directory containing license files to classify (batch mode)",
    )
    predict_parser.add_argument(
        "--output", "-o",
        help="Output file path (default: stdout)",
    )
    predict_parser.add_argument(
        "--format",
        choices=["text", "json", "jsonl", "csv"],
        default="text",
        help="Output format (default: text)",
    )
    predict_parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=1,
        help="Number of top predictions to return (default: 1)",
    )
    predict_parser.add_argument(
        "--explain",
        action="store_true",
        help="Show top contributing features for the prediction",
    )
    predict_parser.add_argument(
        "--model", "-m",
        default=MODEL_VERSION,
        help=f"Model version to use (default: {MODEL_VERSION})",
    )
    predict_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar in batch mode",
    )
    predict_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Handle commands
    if args.command == "predict":
        # Import and run predict module
        from src.inference.predict import main as predict_main
        
        # Convert args to the format expected by predict.main()
        # We'll pass args directly since they have the same structure
        sys.exit(predict_main(args))
    elif args.command is None:
        parser.print_help()
        sys.exit(1)
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
