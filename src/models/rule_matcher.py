"""
Rule-Based License Matcher

Implements high-precision matching using:
1. Exact matching (normalized text hash comparison)
2. Fuzzy matching (Levenshtein distance)
3. Keyword pattern matching (regex-based)

Each method returns confidence scores to indicate match quality.
"""

import logging
import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Pattern
from enum import Enum

from rapidfuzz import fuzz
from ..data.preprocess import normalize_license_text, detect_and_decode
from ..config import (
    DATA_RAW_DIR,
    SPDX_OFFICIAL_DIR,
    TARGET_LICENSES,
    MODELS_DIR,
)

logger = logging.getLogger(__name__)


class MatchMethod(str, Enum):
    """Enumeration of matching methods."""
    EXACT = "exact"
    FUZZY = "fuzzy"
    KEYWORD = "keyword"
    NONE = "none"


@dataclass
class RuleMatchResult:
    """
    Result of a rule-based license match.
    
    Attributes:
        spdx_id: Matched SPDX license identifier (primary match)
        confidence: Match confidence score (0.0 to 1.0)
        method: Method used for matching (exact, fuzzy, keyword)
        matched_text: Portion of text that matched (for debugging)
        similarity: Similarity ratio for fuzzy matches (optional)
        patterns_matched: Number of keyword patterns matched (optional)
        all_matches: List of all matching license IDs when text matches multiple licenses
    """
    spdx_id: str
    confidence: float
    method: MatchMethod
    matched_text: Optional[str] = None
    similarity: Optional[float] = None
    patterns_matched: Optional[int] = None
    all_matches: Optional[List[str]] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"RuleMatchResult(spdx_id={self.spdx_id}, "
                f"confidence={self.confidence:.3f}, method={self.method.value})")


class RuleMatcher:
    """
    Rule-based license matcher using multiple strategies.
    
    Matches are attempted in priority order:
    1. Exact match (hash-based, confidence=1.0)
    2. Fuzzy match (Levenshtein, confidence=0.90-0.99)
    3. Keyword pattern match (regex, confidence=0.70-0.89)
    
    Each method has configurable thresholds.
    """
    
    def __init__(
        self,
        exact_match: bool = True,
        fuzzy_match: bool = True,
        keyword_match: bool = True,
        fuzzy_threshold: float = 0.95,
        keyword_threshold: float = 0.70,
    ):
        """
        Initialize the rule matcher.
        
        Args:
            exact_match: Enable exact hash matching
            fuzzy_match: Enable fuzzy matching
            keyword_match: Enable keyword pattern matching
            fuzzy_threshold: Minimum similarity for fuzzy match (0.0-1.0)
            keyword_threshold: Minimum confidence for keyword match (0.0-1.0)
        """
        self.exact_match_enabled = exact_match
        self.fuzzy_match_enabled = fuzzy_match
        self.keyword_match_enabled = keyword_match
        self.fuzzy_threshold = fuzzy_threshold
        self.keyword_threshold = keyword_threshold
        
        # Storage for canonical texts and indices
        self.canonical_texts: Dict[str, List[str]] = {}  # spdx_id -> [text1, text2, ...]
        self.hash_index: Dict[str, List[str]] = {}  # text_hash -> [spdx_id1, spdx_id2, ...]
        self.patterns: Dict[str, List[Pattern]] = {}  # spdx_id -> [compiled_patterns]
        
        # Extended pattern support for variant distinction
        self.negative_patterns: Dict[str, List[Pattern]] = {}  # spdx_id -> patterns that must NOT match
        self.requires_any_patterns: Dict[str, List[Pattern]] = {}  # spdx_id -> at least one must match
        self.pattern_weights: Dict[str, float] = {}  # spdx_id -> weight multiplier
        
        logger.info("Initializing RuleMatcher")
        logger.info(f"  Exact matching: {exact_match}")
        logger.info(f"  Fuzzy matching: {fuzzy_match} (threshold={fuzzy_threshold})")
        logger.info(f"  Keyword matching: {keyword_match} (threshold={keyword_threshold})")
        
        # Load canonical texts and build indices
        self._load_canonical_texts()
        self._build_hash_index()
        
        # Load keyword patterns if enabled
        if self.keyword_match_enabled:
            self._load_patterns()
    
    def _load_canonical_texts(self):
        """
        Load canonical license texts from SPDX official source.
        
        Loads all target licenses and stores normalized versions.
        """
        logger.info(f"Loading canonical texts from {SPDX_OFFICIAL_DIR}")
        
        spdx_dir = Path(SPDX_OFFICIAL_DIR)
        if not spdx_dir.exists():
            logger.warning(f"SPDX directory not found: {spdx_dir}")
            return
        
        loaded_count = 0
        for spdx_id in TARGET_LICENSES:
            # Try to find the canonical text file
            text_file = spdx_dir / f"{spdx_id}.txt"
            
            if text_file.exists():
                try:
                    # Read and decode (returns tuple)
                    raw_text, encoding, confidence = detect_and_decode(str(text_file))
                    
                    # Normalize
                    normalized = normalize_license_text(raw_text)
                    
                    # Store (one text per license for now)
                    if spdx_id not in self.canonical_texts:
                        self.canonical_texts[spdx_id] = []
                    self.canonical_texts[spdx_id].append(normalized)
                    
                    loaded_count += 1
                    logger.debug(f"  Loaded {spdx_id}: {len(normalized)} chars")
                    
                except Exception as e:
                    logger.error(f"  Failed to load {spdx_id}: {e}")
            else:
                logger.warning(f"  Missing canonical text for {spdx_id}")
        
        logger.info(f"Loaded {loaded_count}/{len(TARGET_LICENSES)} canonical texts")
    
    def _build_hash_index(self):
        """
        Build hash index for O(1) exact match lookup.
        
        Creates SHA-256 hashes of all canonical texts for fast exact matching.
        Handles hash collisions by storing multiple license IDs per hash.
        """
        logger.info("Building hash index for exact matching")
        
        hash_count = 0
        collision_count = 0
        for spdx_id, texts in self.canonical_texts.items():
            for text in texts:
                text_hash = self._compute_hash(text)
                if text_hash not in self.hash_index:
                    self.hash_index[text_hash] = []
                if spdx_id not in self.hash_index[text_hash]:
                    self.hash_index[text_hash].append(spdx_id)
                    if len(self.hash_index[text_hash]) > 1:
                        collision_count += 1
                hash_count += 1
        
        logger.info(f"Built hash index with {len(self.hash_index)} unique hashes from {hash_count} texts")
        if collision_count > 0:
            logger.info(f"  Found {collision_count} hash collisions (licenses with identical text)")
    
    def _compute_hash(self, text: str) -> str:
        """
        Compute SHA-256 hash of text.
        
        Args:
            text: Input text (should be normalized)
            
        Returns:
            Hexadecimal hash string
        """
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    
    def _load_patterns(self):
        """
        Load keyword patterns from JSON file and compile regexes.
        
        Compiles all patterns for fast matching.
        Supports negative_patterns and requires_any for variant distinction.
        """
        patterns_file = MODELS_DIR / "rule_patterns.json"
        
        if not patterns_file.exists():
            logger.warning(f"Patterns file not found: {patterns_file}")
            logger.warning("Keyword matching will be disabled until patterns are created")
            self.keyword_match_enabled = False
            return
        
        try:
            with open(patterns_file, 'r', encoding='utf-8') as f:
                patterns_data = json.load(f)
            
            # Initialize storage for extended pattern data
            self.negative_patterns: Dict[str, List[re.Pattern]] = {}
            self.requires_any_patterns: Dict[str, List[re.Pattern]] = {}
            self.pattern_weights: Dict[str, float] = {}
            
            # Compile patterns for each license
            pattern_count = 0
            for license_data in patterns_data.get('licenses', []):
                spdx_id = license_data['spdx_id']
                patterns = license_data['patterns']
                weight = license_data.get('weight', 1.0)
                
                # Store weight
                self.pattern_weights[spdx_id] = weight
                
                # Compile positive patterns
                compiled_patterns = []
                for pattern_str in patterns:
                    try:
                        compiled = re.compile(pattern_str, re.IGNORECASE | re.DOTALL)
                        compiled_patterns.append(compiled)
                        pattern_count += 1
                    except re.error as e:
                        logger.warning(f"Invalid pattern for {spdx_id}: {pattern_str} - {e}")
                
                self.patterns[spdx_id] = compiled_patterns
                
                # Compile negative patterns (patterns that should NOT match)
                negative_patterns = license_data.get('negative_patterns', [])
                if negative_patterns:
                    compiled_negatives = []
                    for pattern_str in negative_patterns:
                        try:
                            compiled = re.compile(pattern_str, re.IGNORECASE | re.DOTALL)
                            compiled_negatives.append(compiled)
                        except re.error as e:
                            logger.warning(f"Invalid negative pattern for {spdx_id}: {pattern_str} - {e}")
                    self.negative_patterns[spdx_id] = compiled_negatives
                
                # Compile requires_any patterns (at least one must match)
                requires_any = license_data.get('requires_any', [])
                if requires_any:
                    compiled_requires = []
                    for pattern_str in requires_any:
                        try:
                            compiled = re.compile(pattern_str, re.IGNORECASE | re.DOTALL)
                            compiled_requires.append(compiled)
                        except re.error as e:
                            logger.warning(f"Invalid requires_any pattern for {spdx_id}: {pattern_str} - {e}")
                    self.requires_any_patterns[spdx_id] = compiled_requires
            
            logger.info(f"Loaded and compiled {pattern_count} patterns for {len(self.patterns)} licenses")
            logger.info(f"  - {len(self.negative_patterns)} licenses with negative patterns")
            logger.info(f"  - {len(self.requires_any_patterns)} licenses with requires_any patterns")
            
        except Exception as e:
            logger.error(f"Failed to load patterns: {e}")
            self.keyword_match_enabled = False
    
    def get_canonical_texts(self, spdx_id: str) -> List[str]:
        """
        Get canonical texts for a specific license.
        
        Args:
            spdx_id: SPDX license identifier
            
        Returns:
            List of canonical text variants (usually just one)
        """
        return self.canonical_texts.get(spdx_id, [])
    
    def match(
        self,
        text: str,
        top_k: int = 1,
    ) -> Optional[RuleMatchResult]:
        """
        Match input text against known licenses.
        
        Tries matching methods in priority order:
        1. Exact match (if enabled)
        2. Fuzzy match (if enabled)
        3. Keyword match (if enabled)
        
        Args:
            text: Input license text to match
            top_k: Return top-k matches (currently only supports k=1)
            
        Returns:
            RuleMatchResult if match found, None otherwise
        """
        # Normalize input text
        normalized_text = normalize_license_text(text)
        
        logger.debug(f"Matching text ({len(normalized_text)} chars)")
        
        # Try exact match first (highest priority)
        if self.exact_match_enabled:
            result = self._exact_match(normalized_text)
            if result:
                logger.info(f"  Exact match: {result.spdx_id}")
                return result
        
        # Try fuzzy match (medium priority)
        if self.fuzzy_match_enabled:
            result = self._fuzzy_match(normalized_text)
            if result:
                logger.info(f"  Fuzzy match: {result.spdx_id} (confidence={result.confidence:.3f})")
                return result
        
        # Try keyword match (lowest priority)
        if self.keyword_match_enabled:
            result = self._keyword_match(normalized_text)
            if result:
                logger.info(f"  Keyword match: {result.spdx_id} (confidence={result.confidence:.3f})")
                return result
        
        logger.debug("  No match found")
        return None
    
    def match_top_k(self, text: str, k: int = 3) -> List[RuleMatchResult]:
        """
        Return top-k matches (not fully implemented yet).
        
        Args:
            text: Input license text
            k: Number of top matches to return
            
        Returns:
            List of match results, sorted by confidence (descending)
        """
        # For now, just return single match
        result = self.match(text, top_k=k)
        return [result] if result else []
    
    def _exact_match(self, normalized_text: str) -> Optional[RuleMatchResult]:
        """
        Perform exact hash-based matching.
        
        Args:
            normalized_text: Normalized input text
            
        Returns:
            RuleMatchResult with confidence=1.0 if exact match found
        """
        text_hash = self._compute_hash(normalized_text)
        
        if text_hash in self.hash_index:
            spdx_ids = self.hash_index[text_hash]
            
            # If multiple licenses have identical text, return all of them
            # The primary ID is the first one (alphabetically sorted during index build)
            primary_id = spdx_ids[0]
            
            # Build matched text info
            if len(spdx_ids) > 1:
                matched_info = f"Matched {len(spdx_ids)} licenses: {', '.join(spdx_ids)}"
            else:
                matched_info = normalized_text[:100] + "..." if len(normalized_text) > 100 else normalized_text
            
            return RuleMatchResult(
                spdx_id=primary_id,
                confidence=1.0,
                method=MatchMethod.EXACT,
                matched_text=matched_info,
                all_matches=spdx_ids if len(spdx_ids) > 1 else None,  # Store all matching IDs
            )
        
        return None
    
    def _fuzzy_match(self, normalized_text: str) -> Optional[RuleMatchResult]:
        """
        Perform fuzzy matching using Levenshtein distance.
        
        Compares input text against all canonical texts using rapidfuzz.
        Early termination if text length differs by more than 10%.
        Maps similarity ratio to confidence score.
        
        Args:
            normalized_text: Normalized input text
            
        Returns:
            RuleMatchResult if similarity above threshold
        """
        if not normalized_text:
            return None
        
        input_len = len(normalized_text)
        best_match = None
        best_score = 0.0
        best_spdx_id = None
        
        # Compare against all canonical texts
        for spdx_id, texts in self.canonical_texts.items():
            for canonical_text in texts:
                canonical_len = len(canonical_text)
                
                # Early termination: skip if length differs by more than 10%
                length_ratio = min(input_len, canonical_len) / max(input_len, canonical_len)
                if length_ratio < 0.90:
                    continue
                
                # Compute similarity ratio using rapidfuzz
                # Use ratio() for normalized Levenshtein distance (0-100 scale)
                similarity = fuzz.ratio(normalized_text, canonical_text) / 100.0
                
                if similarity > best_score:
                    best_score = similarity
                    best_spdx_id = spdx_id
                    best_match = canonical_text
        
        # Check if best match exceeds threshold
        if best_score >= self.fuzzy_threshold:
            # Map similarity ratio to confidence score
            # 0.95 similarity → 0.90 confidence
            # 1.00 similarity → 0.99 confidence (not 1.0, reserved for exact)
            # Linear mapping: conf = 0.90 + (sim - 0.95) * 1.8
            # At sim=0.95: conf=0.90, at sim=1.0: conf=0.90+0.05*1.8=0.99
            confidence = min(0.99, 0.90 + (best_score - self.fuzzy_threshold) * 1.8)
            
            logger.debug(f"Fuzzy match: {best_spdx_id} (similarity={best_score:.3f}, confidence={confidence:.3f})")
            
            return RuleMatchResult(
                spdx_id=best_spdx_id,
                confidence=confidence,
                method=MatchMethod.FUZZY,
                matched_text=best_match[:100] + "..." if len(best_match) > 100 else best_match,
                similarity=best_score,
            )
        
        return None
    
    def _keyword_match(self, normalized_text: str) -> Optional[RuleMatchResult]:
        """
        Perform keyword pattern matching using regex patterns.
        
        Scores licenses based on how many patterns match. More matched
        patterns indicate higher confidence.
        
        Supports:
        - negative_patterns: Patterns that must NOT match (for variant distinction)
        - requires_any: At least one pattern must match (for -or-later detection)
        - weight: Pattern weight multiplier for scoring
        
        Args:
            normalized_text: Normalized input text
            
        Returns:
            RuleMatchResult if patterns matched above threshold
        """
        if not self.keyword_match_enabled or not self.patterns:
            return None
        
        logger.debug("Attempting keyword pattern matching")
        
        # Score each license based on pattern matches
        scores: Dict[str, float] = {}  # spdx_id -> weighted score
        match_details: Dict[str, Dict] = {}  # spdx_id -> match info
        
        for spdx_id, patterns in self.patterns.items():
            matched_count = 0
            
            # Check positive patterns
            for pattern in patterns:
                if pattern.search(normalized_text):
                    matched_count += 1
            
            # Skip if no positive patterns matched
            if matched_count == 0:
                continue
            
            # Check negative patterns (must NOT match)
            if spdx_id in self.negative_patterns:
                negative_match = False
                for neg_pattern in self.negative_patterns[spdx_id]:
                    if neg_pattern.search(normalized_text):
                        negative_match = True
                        logger.debug(f"  {spdx_id}: negative pattern matched, skipping")
                        break
                if negative_match:
                    continue  # Skip this license if negative pattern matched
            
            # Check requires_any patterns (at least one must match)
            if spdx_id in self.requires_any_patterns:
                requires_satisfied = False
                for req_pattern in self.requires_any_patterns[spdx_id]:
                    if req_pattern.search(normalized_text):
                        requires_satisfied = True
                        break
                if not requires_satisfied:
                    logger.debug(f"  {spdx_id}: requires_any not satisfied, skipping")
                    continue  # Skip if none of the required patterns matched
            
            # Apply weight multiplier
            weight = getattr(self, 'pattern_weights', {}).get(spdx_id, 1.0)
            weighted_score = matched_count * weight
            
            scores[spdx_id] = weighted_score
            match_details[spdx_id] = {
                'matched_count': matched_count,
                'total_patterns': len(patterns),
                'weight': weight
            }
        
        # No matches at all
        if not scores:
            logger.debug("No keyword patterns matched")
            return None
        
        # Find the license with highest weighted score
        best_spdx_id = max(scores, key=scores.get)
        details = match_details[best_spdx_id]
        best_matched_count = details['matched_count']
        total_patterns = details['total_patterns']
        
        # Calculate match ratio
        match_ratio = best_matched_count / total_patterns if total_patterns > 0 else 0
        
        # Map match ratio to confidence score
        # 100% match (all patterns) → 0.89 confidence
        # 75% match (3/4 patterns) → 0.82 confidence
        # 50% match (2/4 patterns) → 0.75 confidence
        # Linear mapping: conf = 0.70 + match_ratio * 0.19
        confidence = 0.70 + match_ratio * 0.19
        
        # Check if confidence exceeds threshold
        if confidence < self.keyword_threshold:
            logger.debug(f"Keyword match confidence {confidence:.3f} below threshold {self.keyword_threshold}")
            return None
        
        # Check for conflicts (multiple licenses with similar scores)
        best_score = scores[best_spdx_id]
        conflict_licenses = [lid for lid, score in scores.items() if score == best_score and lid != best_spdx_id]
        if conflict_licenses:
            logger.debug(f"Conflicting matches: {best_spdx_id} vs {conflict_licenses}")
            # Still return the first one (deterministic based on dict ordering)
        
        logger.debug(f"Keyword match: {best_spdx_id} (matched {best_matched_count}/{total_patterns} patterns, confidence={confidence:.3f})")
        
        return RuleMatchResult(
            spdx_id=best_spdx_id,
            confidence=confidence,
            method=MatchMethod.KEYWORD,
            matched_text=f"{best_matched_count}/{total_patterns} patterns matched",
            similarity=match_ratio,
        )
    
    def get_stats(self) -> dict:
        """
        Get statistics about loaded data.
        
        Returns:
            Dictionary with counts and configuration
        """
        return {
            "canonical_texts_count": len(self.canonical_texts),
            "hash_index_size": len(self.hash_index),
            "patterns_count": len(self.patterns),
            "exact_match_enabled": self.exact_match_enabled,
            "fuzzy_match_enabled": self.fuzzy_match_enabled,
            "keyword_match_enabled": self.keyword_match_enabled,
            "fuzzy_threshold": self.fuzzy_threshold,
            "keyword_threshold": self.keyword_threshold,
        }
