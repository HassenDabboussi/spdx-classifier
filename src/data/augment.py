"""
Data augmentation for license text classification.

This module provides text augmentation techniques to increase training
data diversity and improve model robustness.
"""

import random
import logging
from typing import List, Dict, Optional, Callable
from pathlib import Path

from src.config import RANDOM_SEED, AUGMENTATION_RATIOS

logger = logging.getLogger(__name__)


# =============================================================================
# Augmentation Functions
# =============================================================================

def truncate_text(text: str, ratio: float = 0.5) -> str:
    """
    Truncate text to a specified ratio of its length.
    
    Keeps the first N% of the text, useful for simulating:
    - Partial license files
    - License headers without full text
    - Truncated README files
    
    Args:
        text: Input text
        ratio: Proportion of text to keep (0.0 to 1.0)
    
    Returns:
        Truncated text
    """
    if ratio >= 1.0:
        return text
    
    if ratio <= 0.0:
        return ""
    
    # Truncate by character count
    target_length = int(len(text) * ratio)
    truncated = text[:target_length]
    
    # Try to end at a word boundary
    last_space = truncated.rfind(" ")
    if last_space > target_length * 0.9:  # Only if we're close to target
        truncated = truncated[:last_space]
    
    return truncated.strip()


def extract_header(text: str, lines_ratio: float = 0.2) -> str:
    """
    Extract header portion of license text.
    
    Takes the first N% of lines, useful for:
    - License files with headers only
    - Short license notices
    - README license sections
    
    Args:
        text: Input text
        lines_ratio: Proportion of lines to keep
    
    Returns:
        Header text
    """
    lines = text.split("\n")
    num_lines = max(1, int(len(lines) * lines_ratio))
    header = "\n".join(lines[:num_lines])
    return header.strip()


def add_whitespace_variation(text: str, intensity: float = 0.3) -> str:
    """
    Add random whitespace variations to text.
    
    Simulates real-world formatting differences:
    - Extra spaces between words
    - Extra newlines between paragraphs
    - Random indentation
    
    Args:
        text: Input text
        intensity: How aggressively to add whitespace (0.0 to 1.0)
    
    Returns:
        Text with whitespace variations
    """
    if intensity <= 0:
        return text
    
    # Add extra spaces between words (randomly)
    words = text.split(" ")
    for i in range(len(words) - 1):
        if random.random() < intensity * 0.3:
            words[i] += " " * random.randint(1, 3)
    text = " ".join(words)
    
    # Add extra newlines between paragraphs
    lines = text.split("\n")
    result = []
    for line in lines:
        result.append(line)
        if line.strip() and random.random() < intensity * 0.2:
            result.append("")  # Extra blank line
    
    return "\n".join(result)


def insert_copyright_holder(text: str, company_name: Optional[str] = None) -> str:
    """
    Insert or replace copyright holder name.
    
    Simulates different copyright holders using the same license.
    
    Args:
        text: Input text
        company_name: Company name to insert (random if None)
    
    Returns:
        Text with inserted copyright holder
    """
    if company_name is None:
        # Random company names
        companies = [
            "Acme Corporation",
            "Example Inc.",
            "Test Software Foundation",
            "Open Source Collective",
            "Developer Community",
            "Tech Innovations LLC",
            "Code Contributors",
            "Software Alliance",
        ]
        company_name = random.choice(companies)
    
    # Try to find and replace existing copyright holder
    import re
    
    # Pattern: Copyright (c) YYYY Name/Company
    # Must be at start of line or after whitespace to avoid matching words like "without copyright"
    pattern = r"(?:^|\n)(Copyright\s+(?:\([cC]\)\s+)?(?:\d{4}(?:\s*-\s*\d{4})?\s+)?)[^\n]+"
    
    if re.search(pattern, text, re.MULTILINE | re.IGNORECASE):
        # Replace existing
        replacement = r"\n\1" + company_name
        text = re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE | re.IGNORECASE)
        # Clean up potential double newlines at start
        text = text.lstrip('\n')
    else:
        # Insert at the beginning
        text = f"Copyright (c) {company_name}\n\n" + text
    
    return text


def apply_case_variation(text: str, variation: str = "upper_header") -> str:
    """
    Apply case variations to text.
    
    Variations:
    - upper_header: First paragraph in uppercase
    - lower_all: Entire text in lowercase
    - title_case: Title case for each line
    
    Args:
        text: Input text
        variation: Type of case variation
    
    Returns:
        Text with case variation
    """
    if variation == "upper_header":
        # Make first paragraph uppercase
        paragraphs = text.split("\n\n")
        if paragraphs:
            paragraphs[0] = paragraphs[0].upper()
        return "\n\n".join(paragraphs)
    
    elif variation == "lower_all":
        return text.lower()
    
    elif variation == "title_case":
        lines = text.split("\n")
        lines = [line.title() if line.strip() else line for line in lines]
        return "\n".join(lines)
    
    else:
        return text


def add_noise(text: str, noise_level: float = 0.01) -> str:
    """
    Add character-level noise to text.
    
    Simulates OCR errors, typos, and encoding issues.
    
    Args:
        text: Input text
        noise_level: Probability of noise per character (0.0 to 1.0)
    
    Returns:
        Text with noise
    """
    if noise_level <= 0:
        return text
    
    chars = list(text)
    for i in range(len(chars)):
        if chars[i].isalnum() and random.random() < noise_level:
            # Random character substitution
            if chars[i].islower():
                chars[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
            elif chars[i].isupper():
                chars[i] = random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            elif chars[i].isdigit():
                chars[i] = random.choice("0123456789")
    
    return "".join(chars)


# =============================================================================
# Composite Augmentation
# =============================================================================

def augment_text(
    text: str,
    augmentations: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> str:
    """
    Apply random augmentations to text.
    
    Args:
        text: Input text
        augmentations: List of augmentation types to apply (random if None)
        seed: Random seed for reproducibility
    
    Returns:
        Augmented text
    """
    if seed is not None:
        random.seed(seed)
    
    # Default augmentation set
    if augmentations is None:
        augmentations = random.sample(
            ["truncate", "header", "whitespace", "copyright", "case"],
            k=random.randint(1, 3),
        )
    
    result = text
    
    for aug in augmentations:
        if aug == "truncate_25":
            result = truncate_text(result, ratio=0.25)
        elif aug == "truncate_50":
            result = truncate_text(result, ratio=0.50)
        elif aug == "truncate_75":
            result = truncate_text(result, ratio=0.75)
        elif aug == "header_20":
            result = extract_header(result, lines_ratio=0.20)
        elif aug == "header_30":
            result = extract_header(result, lines_ratio=0.30)
        elif aug == "whitespace":
            result = add_whitespace_variation(result, intensity=0.3)
        elif aug == "copyright":
            result = insert_copyright_holder(result)
        elif aug == "case_upper_header":
            result = apply_case_variation(result, "upper_header")
        elif aug == "case_lower":
            result = apply_case_variation(result, "lower_all")
        elif aug == "case_title":
            result = apply_case_variation(result, "title_case")
        elif aug == "noise_low":
            result = add_noise(result, noise_level=0.005)
        elif aug == "noise_medium":
            result = add_noise(result, noise_level=0.01)
    
    return result


def generate_augmented_dataset(
    text: str,
    label: str,
    augmentation_config: Optional[Dict[str, int]] = None,
    base_seed: int = RANDOM_SEED,
) -> List[Dict]:
    """
    Generate multiple augmented versions of a text.
    
    Args:
        text: Original license text
        label: License label (SPDX ID)
        augmentation_config: Dict mapping augmentation type to count
        base_seed: Base random seed
    
    Returns:
        List of augmented samples, each with 'text', 'label', 'augmentation' keys
    """
    if augmentation_config is None:
        augmentation_config = AUGMENTATION_RATIOS
    
    samples = []
    
    # Add original
    samples.append({
        "text": text,
        "label": label,
        "augmentation": "original",
        "augmentation_params": {},
    })
    
    sample_id = 0
    
    # Generate augmented versions
    for aug_type, count in augmentation_config.items():
        for i in range(count):
            seed = base_seed + sample_id
            
            # Apply specific augmentation
            if aug_type == "truncation_25":
                augmented = truncate_text(text, ratio=0.25)
                params = {"type": "truncate", "ratio": 0.25}
            elif aug_type == "truncation_50":
                augmented = truncate_text(text, ratio=0.50)
                params = {"type": "truncate", "ratio": 0.50}
            elif aug_type == "truncation_75":
                augmented = truncate_text(text, ratio=0.75)
                params = {"type": "truncate", "ratio": 0.75}
            elif aug_type == "header_20":
                augmented = extract_header(text, lines_ratio=0.20)
                params = {"type": "header", "lines_ratio": 0.20}
            elif aug_type == "header_30":
                augmented = extract_header(text, lines_ratio=0.30)
                params = {"type": "header", "lines_ratio": 0.30}
            elif aug_type == "whitespace":
                random.seed(seed)
                augmented = add_whitespace_variation(text, intensity=0.3)
                params = {"type": "whitespace", "intensity": 0.3}
            elif aug_type == "copyright":
                random.seed(seed)
                augmented = insert_copyright_holder(text)
                params = {"type": "copyright"}
            elif aug_type == "case_upper":
                augmented = apply_case_variation(text, "upper_header")
                params = {"type": "case", "variation": "upper_header"}
            elif aug_type == "case_lower":
                augmented = apply_case_variation(text, "lower_all")
                params = {"type": "case", "variation": "lower_all"}
            else:
                # Random composite augmentation
                random.seed(seed)
                augmented = augment_text(text, seed=seed)
                params = {"type": "random", "seed": seed}
            
            samples.append({
                "text": augmented,
                "label": label,
                "augmentation": aug_type,
                "augmentation_params": params,
            })
            
            sample_id += 1
    
    logger.debug(f"Generated {len(samples)} samples (1 original + {len(samples)-1} augmented) for {label}")
    
    return samples


# =============================================================================
# Batch Augmentation
# =============================================================================

def augment_dataset_from_manifest(
    manifest_data: List[Dict],
    augmentation_config: Optional[Dict[str, int]] = None,
    base_seed: int = RANDOM_SEED,
) -> List[Dict]:
    """
    Augment entire dataset from manifest.
    
    Args:
        manifest_data: List of samples with 'text' and 'label' keys
        augmentation_config: Augmentation configuration
        base_seed: Base random seed
    
    Returns:
        List of all samples (original + augmented)
    """
    all_samples = []
    
    for i, sample in enumerate(manifest_data):
        text = sample["text"]
        label = sample["label"]
        
        # Generate augmented versions
        seed = base_seed + i * 1000  # Ensure different seeds per original
        augmented_samples = generate_augmented_dataset(
            text,
            label,
            augmentation_config=augmentation_config,
            base_seed=seed,
        )
        
        all_samples.extend(augmented_samples)
    
    logger.info(f"Augmented dataset: {len(manifest_data)} original → {len(all_samples)} total samples")
    
    return all_samples


# =============================================================================
# CLI Interface
# =============================================================================

def main():
    """Command-line interface for augmentation testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test augmentation functions")
    parser.add_argument("text", help="Text to augment")
    parser.add_argument(
        "--augmentations",
        nargs="+",
        help="Augmentation types to apply",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed",
    )
    
    args = parser.parse_args()
    
    result = augment_text(args.text, augmentations=args.augmentations, seed=args.seed)
    print(result)


if __name__ == "__main__":
    main()
