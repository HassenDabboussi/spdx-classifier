"""
Command-line interface for SPDX license classification.

This module provides a CLI for classifying license texts from files,
directories, or inline text.

Usage:
    python -m src.inference.predict --file LICENSE.txt
    python -m src.inference.predict --text "MIT License..."
    python -m src.inference.predict --dir ./licenses --format json
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
import csv

from src.config import MODEL_VERSION
from src.models.model_loader import load_model
from src.inference.explain import get_top_features

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def read_file_with_fallback(file_path: Path) -> str:
    """
    Read file content with encoding fallback.
    
    Tries UTF-8 first, then falls back to other encodings.
    
    Args:
        file_path: Path to the file to read
        
    Returns:
        File content as string
        
    Raises:
        UnicodeDecodeError: If all encodings fail
    """
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
            logger.debug(f"Successfully read {file_path} with {encoding} encoding")
            return content
        except UnicodeDecodeError:
            continue
    
    # If all encodings fail, raise error
    raise UnicodeDecodeError(
        'utf-8', b'', 0, 1,
        f"Could not decode file {file_path} with any supported encoding"
    )


def classify_text(
    model,
    text: str,
    top_k: int = 1,
    explain: bool = False
) -> Dict[str, Any]:
    """
    Classify a single license text.
    
    Args:
        model: Loaded model instance
        text: License text to classify
        top_k: Number of top predictions to return
        explain: Whether to include explanation (top features)
        
    Returns:
        Dictionary with prediction results
    """
    result = model.predict(text)
    
    # Get top-k predictions if requested
    top_predictions = []
    if top_k > 1:
        proba_dict = model.predict_proba(text)
        sorted_preds = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)
        top_predictions = [
            {"spdx_id": spdx_id, "confidence": float(conf)}
            for spdx_id, conf in sorted_preds[:top_k]
        ]
    
    output = {
        "spdx_id": result.spdx_id,
        "confidence": float(result.confidence),
        "method": str(result.method)  # Convert enum to string
    }
    
    # Include ambiguity information when present
    if result.is_ambiguous:
        output["is_ambiguous"] = True
        output["all_matches"] = result.all_matches
        output["ambiguity_note"] = result.ambiguity_note
    
    if top_k > 1:
        output["top_predictions"] = top_predictions
    
    if explain and result.spdx_id != "UNKNOWN":
        try:
            features = get_top_features(model, text, result.spdx_id, top_n=10)
            output["explanation"] = {
                "top_features": [
                    {"feature": feat, "weight": float(weight)}
                    for feat, weight in features
                ]
            }
        except Exception as e:
            logger.warning(f"Could not generate explanation: {e}")
            output["explanation"] = None
    
    return output


def classify_file(
    model,
    file_path: Path,
    top_k: int = 1,
    explain: bool = False
) -> Dict[str, Any]:
    """
    Classify a license file.
    
    Args:
        model: Loaded model instance
        file_path: Path to license file
        top_k: Number of top predictions to return
        explain: Whether to include explanation
        
    Returns:
        Dictionary with prediction results including file path
    """
    try:
        text = read_file_with_fallback(file_path)
        result = classify_text(model, text, top_k, explain)
        result["file"] = str(file_path)
        result["status"] = "success"
        return result
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return {
            "file": str(file_path),
            "status": "error",
            "error": str(e)
        }


def classify_directory(
    model,
    dir_path: Path,
    top_k: int = 1,
    explain: bool = False,
    show_progress: bool = True
) -> List[Dict[str, Any]]:
    """
    Classify all license files in a directory.
    
    Args:
        model: Loaded model instance
        dir_path: Path to directory containing license files
        top_k: Number of top predictions to return
        explain: Whether to include explanation
        show_progress: Whether to show progress bar
        
    Returns:
        List of prediction results
    """
    # Find all text files (common license file patterns)
    license_patterns = ['*.txt', '*.md', 'LICENSE*', 'COPYING*', 'COPYRIGHT*']
    files = []
    for pattern in license_patterns:
        files.extend(dir_path.rglob(pattern))
    
    # Remove duplicates and sort
    files = sorted(set(files))
    
    if not files:
        logger.warning(f"No license files found in {dir_path}")
        return []
    
    logger.info(f"Found {len(files)} files to classify")
    
    results = []
    
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(files, desc="Classifying", unit="file")
        except ImportError:
            logger.warning("tqdm not installed, progress bar disabled")
            iterator = files
    else:
        iterator = files
    
    for file_path in iterator:
        result = classify_file(model, file_path, top_k, explain)
        results.append(result)
    
    return results


def format_output_text(results: List[Dict[str, Any]]) -> str:
    """Format results as human-readable text."""
    lines = []
    
    for result in results:
        if result.get("status") == "error":
            lines.append(f"❌ {result['file']}: ERROR - {result['error']}")
        else:
            file_name = result.get("file", "stdin")
            spdx_id = result["spdx_id"]
            confidence = result["confidence"]
            method = result["method"]
            
            lines.append(f"\n{'=' * 60}")
            lines.append(f"File: {file_name}")
            lines.append(f"{'=' * 60}")
            lines.append(f"License: {spdx_id}")
            lines.append(f"Confidence: {confidence:.2%}")
            lines.append(f"Method: {method}")
            
            # Show ambiguity warning if present
            if result.get("is_ambiguous"):
                lines.append(f"\n⚠️  AMBIGUOUS: This text matches multiple licenses")
                lines.append(f"   Possible matches: {', '.join(result['all_matches'])}")
                lines.append(f"   Note: {result['ambiguity_note']}")
            
            if "top_predictions" in result:
                lines.append(f"\nTop {len(result['top_predictions'])} Predictions:")
                for i, pred in enumerate(result["top_predictions"], 1):
                    lines.append(f"  {i}. {pred['spdx_id']}: {pred['confidence']:.2%}")
            
            if result.get("explanation"):
                lines.append("\nTop Contributing Features:")
                for feat in result["explanation"]["top_features"]:
                    lines.append(f"  - {feat['feature']}: {feat['weight']:.4f}")
    
    return "\n".join(lines)


def format_output_json(results: List[Dict[str, Any]], pretty: bool = True) -> str:
    """Format results as JSON."""
    indent = 2 if pretty else None
    return json.dumps(results, indent=indent)


def format_output_jsonl(results: List[Dict[str, Any]]) -> str:
    """Format results as JSON Lines (one JSON object per line)."""
    return "\n".join(json.dumps(r) for r in results)


def format_output_csv(results: List[Dict[str, Any]]) -> str:
    """Format results as CSV."""
    if not results:
        return ""
    
    # Prepare CSV with basic fields
    output = []
    fieldnames = ["file", "spdx_id", "confidence", "method", "status"]
    
    # Add error field if any errors
    if any(r.get("status") == "error" for r in results):
        fieldnames.append("error")
    
    import io
    output_io = io.StringIO()
    writer = csv.DictWriter(output_io, fieldnames=fieldnames)
    writer.writeheader()
    
    for result in results:
        row = {
            "file": result.get("file", "stdin"),
            "spdx_id": result.get("spdx_id", ""),
            "confidence": f"{result.get('confidence', 0):.4f}" if "confidence" in result else "",
            "method": result.get("method", ""),
            "status": result.get("status", "success")
        }
        if "error" in fieldnames:
            row["error"] = result.get("error", "")
        writer.writerow(row)
    
    return output_io.getvalue()


def main(args=None):
    """Main CLI entry point.
    
    Args:
        args: Parsed arguments (optional, for when called from spdx_classifier.__main__)
    """
    if args is None:
        # Parse arguments ourselves
        parser = argparse.ArgumentParser(
            description="SPDX License Classifier - Classify license texts",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Classify a single file
  python -m spdx_classifier predict --file LICENSE.txt
  
  # Classify inline text
  python -m spdx_classifier predict --text "MIT License..."
  
  # Classify all files in a directory
  python -m spdx_classifier predict --dir ./licenses --format json
  
  # Get top-3 predictions with explanations
  python -m spdx_classifier predict --file LICENSE.txt --top-k 3 --explain
  
  # Use v1.0.0 model instead of default v1.1.0
  python -m spdx_classifier predict --file LICENSE.txt --model v1.0.0
        """
        )
        
        # Input sources (mutually exclusive)
        input_group = parser.add_mutually_exclusive_group(required=True)
        input_group.add_argument(
            '--file', '-f',
            type=Path,
            help='Path to a single license file to classify'
        )
        input_group.add_argument(
            '--text', '-t',
            type=str,
            help='License text to classify (inline)'
        )
        input_group.add_argument(
            '--dir', '-d',
            type=Path,
            help='Directory containing license files to classify (batch mode)'
        )
        
        # Output options
        parser.add_argument(
            '--output', '-o',
            type=Path,
            help='Output file path (default: stdout)'
        )
        parser.add_argument(
            '--format',
            choices=['text', 'json', 'jsonl', 'csv'],
            default='text',
            help='Output format (default: text)'
        )
        
        # Prediction options
        parser.add_argument(
            '--top-k', '-k',
            type=int,
            default=1,
            help='Number of top predictions to return (default: 1)'
        )
        parser.add_argument(
            '--explain',
            action='store_true',
            help='Include explanation with top contributing features'
        )
        
        # Model options
        parser.add_argument(
            '--model', '-m',
            type=str,
            default=MODEL_VERSION,
            help=f'Model version to use (default: {MODEL_VERSION})'
        )
        
        # Other options
        parser.add_argument(
            '--no-progress',
            action='store_true',
            help='Disable progress bar in batch mode'
        )
        parser.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Enable verbose logging'
        )
        
        args = parser.parse_args()
    else:
        # Convert attributes if needed
        if hasattr(args, 'file') and isinstance(args.file, str):
            args.file = Path(args.file) if args.file else None
        if hasattr(args, 'dir') and isinstance(args.dir, str):
            args.dir = Path(args.dir) if args.dir else None
        if hasattr(args, 'output') and isinstance(args.output, str):
            args.output = Path(args.output) if args.output else None
    
    # Configure logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.WARNING)
    
    try:
        # Load model
        logger.info(f"Loading model {args.model}...")
        model = load_model(args.model)
        logger.info("Model loaded successfully")
        
        # Process input
        results = []
        
        if args.file:
            # Single file
            if not args.file.exists():
                print(f"Error: File not found: {args.file}", file=sys.stderr)
                sys.exit(1)
            
            result = classify_file(model, args.file, args.top_k, args.explain)
            results = [result]
        
        elif args.text:
            # Inline text
            result = classify_text(model, args.text, args.top_k, args.explain)
            result["file"] = "stdin"
            result["status"] = "success"
            results = [result]
        
        elif args.dir:
            # Directory (batch mode)
            if not args.dir.exists():
                print(f"Error: Directory not found: {args.dir}", file=sys.stderr)
                sys.exit(1)
            
            if not args.dir.is_dir():
                print(f"Error: Not a directory: {args.dir}", file=sys.stderr)
                sys.exit(1)
            
            results = classify_directory(
                model, args.dir, args.top_k, args.explain,
                show_progress=not args.no_progress
            )
        
        # Format output
        if args.format == 'text':
            output = format_output_text(results)
        elif args.format == 'json':
            output = format_output_json(results, pretty=True)
        elif args.format == 'jsonl':
            output = format_output_jsonl(results)
        elif args.format == 'csv':
            output = format_output_csv(results)
        
        # Write output
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(output)
            print(f"Results written to {args.output}")
        else:
            print(output)
        
        # Exit with error code if any classifications failed
        if any(r.get("status") == "error" for r in results):
            sys.exit(1)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
