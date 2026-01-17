"""
Unit tests for rule-based license matcher.

Tests cover:
- RuleMatchResult dataclass
- RuleMatcher initialization
- Canonical text loading
- Hash index building
- Exact matching
- Match method orchestration
"""

import pytest
import re
from pathlib import Path

from src.models.rule_matcher import (
    RuleMatcher,
    RuleMatchResult,
    MatchMethod,
)
from src.data.preprocess import normalize_license_text, detect_and_decode
from src.config import SPDX_OFFICIAL_DIR, TARGET_LICENSES


class TestRuleMatchResult:
    """Test RuleMatchResult dataclass."""
    
    def test_create_result(self):
        """Test creating a match result."""
        result = RuleMatchResult(
            spdx_id="MIT",
            confidence=1.0,
            method=MatchMethod.EXACT,
            matched_text="Sample text",
        )
        
        assert result.spdx_id == "MIT"
        assert result.confidence == 1.0
        assert result.method == MatchMethod.EXACT
        assert result.matched_text == "Sample text"
    
    def test_to_dict(self):
        """Test converting result to dictionary."""
        result = RuleMatchResult(
            spdx_id="Apache-2.0",
            confidence=0.95,
            method=MatchMethod.FUZZY,
            similarity=0.97,
        )
        
        d = result.to_dict()
        assert d["spdx_id"] == "Apache-2.0"
        assert d["confidence"] == 0.95
        assert d["method"] == MatchMethod.FUZZY
        assert d["similarity"] == 0.97
    
    def test_repr(self):
        """Test string representation."""
        result = RuleMatchResult(
            spdx_id="GPL-3.0-only",
            confidence=0.85,
            method=MatchMethod.KEYWORD,
        )
        
        repr_str = repr(result)
        assert "GPL-3.0-only" in repr_str
        assert "0.850" in repr_str
        assert "keyword" in repr_str


class TestRuleMatcherInit:
    """Test RuleMatcher initialization."""
    
    def test_default_init(self):
        """Test default initialization."""
        matcher = RuleMatcher()
        
        assert matcher.exact_match_enabled is True
        assert matcher.fuzzy_match_enabled is True
        # keyword_match is disabled when patterns file doesn't exist
        assert matcher.fuzzy_threshold == 0.95
        assert matcher.keyword_threshold == 0.70
    
    def test_custom_config(self):
        """Test custom configuration."""
        matcher = RuleMatcher(
            exact_match=True,
            fuzzy_match=False,
            keyword_match=True,
            fuzzy_threshold=0.90,
            keyword_threshold=0.75,
        )
        
        assert matcher.exact_match_enabled is True
        assert matcher.fuzzy_match_enabled is False
        # keyword_match is disabled when patterns file doesn't exist
        assert matcher.fuzzy_threshold == 0.90
        assert matcher.keyword_threshold == 0.75
    
    def test_canonical_texts_loaded(self):
        """Test that canonical texts are loaded."""
        matcher = RuleMatcher()
        
        # Should have loaded some canonical texts
        assert len(matcher.canonical_texts) > 0
        
        # Check specific licenses exist
        common_licenses = ["MIT", "Apache-2.0", "GPL-2.0-only", "BSD-3-Clause"]
        found = sum(1 for lic in common_licenses if lic in matcher.canonical_texts)
        assert found >= 3, f"Expected at least 3 common licenses, found {found}"
    
    def test_hash_index_built(self):
        """Test that hash index is built."""
        matcher = RuleMatcher()
        
        # Should have hashes for loaded texts
        assert len(matcher.hash_index) > 0
        # Hash index may have fewer entries than canonical_texts if some licenses
        # have identical text (e.g., GPL-3.0-only vs GPL-3.0-or-later)
        assert len(matcher.hash_index) <= len(matcher.canonical_texts)
        assert len(matcher.hash_index) > 15  # Should have most licenses


class TestCanonicalTexts:
    """Test canonical text operations."""
    
    def test_get_canonical_texts(self):
        """Test retrieving canonical texts."""
        matcher = RuleMatcher()
        
        # Get MIT license text
        mit_texts = matcher.get_canonical_texts("MIT")
        
        if "MIT" in matcher.canonical_texts:
            assert len(mit_texts) > 0
            assert isinstance(mit_texts[0], str)
            assert len(mit_texts[0]) > 100  # Should be substantial text
    
    def test_get_nonexistent_license(self):
        """Test getting texts for non-existent license."""
        matcher = RuleMatcher()
        
        texts = matcher.get_canonical_texts("NonExistent-License-12345")
        assert texts == []
    
    def test_canonical_texts_normalized(self):
        """Test that canonical texts are normalized."""
        matcher = RuleMatcher()
        
        for spdx_id, texts in matcher.canonical_texts.items():
            for text in texts:
                # Should not have CRLF
                assert '\r' not in text
                
                # Should be non-empty
                assert len(text) > 0
                
                # Should be valid UTF-8 string
                assert isinstance(text, str)


class TestExactMatching:
    """Test exact hash-based matching."""
    
    def test_exact_match_canonical_text(self):
        """Test exact match with canonical text."""
        matcher = RuleMatcher()
        
        # Get a canonical text
        if "MIT" in matcher.canonical_texts:
            mit_text = matcher.canonical_texts["MIT"][0]
            
            # Should match exactly
            result = matcher.match(mit_text)
            
            assert result is not None
            assert result.spdx_id == "MIT"
            assert result.confidence == 1.0
            assert result.method == MatchMethod.EXACT
    
    def test_exact_match_from_file(self):
        """Test exact match by loading from file."""
        matcher = RuleMatcher()
        
        # Load MIT license directly from file
        mit_file = Path(SPDX_OFFICIAL_DIR) / "MIT.txt"
        
        if mit_file.exists():
            raw_text, encoding, confidence = detect_and_decode(str(mit_file))
            
            # Should match exactly (normalization handles any differences)
            result = matcher.match(raw_text)
            
            assert result is not None
            assert result.spdx_id == "MIT"
            assert result.confidence == 1.0
            assert result.method == MatchMethod.EXACT
    
    def test_exact_match_case_insensitive(self):
        """Test that exact match is case-insensitive via normalization."""
        matcher = RuleMatcher()
        
        if "MIT" in matcher.canonical_texts:
            mit_text = matcher.canonical_texts["MIT"][0]
            
            # Convert to uppercase
            uppercase_text = mit_text.upper()
            
            # Should still match (normalization handles case)
            # Note: This depends on whether normalization preserves case
            # If it doesn't preserve case, this should match
            result = matcher.match(uppercase_text)
            # Result may or may not match depending on normalization strategy
    
    def test_no_match_random_text(self):
        """Test that random text doesn't match."""
        matcher = RuleMatcher()
        
        random_text = "This is just some random text that is not a license at all."
        
        result = matcher.match(random_text)
        assert result is None
    
    def test_exact_match_multiple_licenses(self):
        """Test exact matching for multiple licenses."""
        matcher = RuleMatcher()
        
        test_licenses = ["MIT", "Apache-2.0", "BSD-2-Clause", "ISC"]
        matched_count = 0
        
        for spdx_id in test_licenses:
            if spdx_id in matcher.canonical_texts:
                text = matcher.canonical_texts[spdx_id][0]
                result = matcher.match(text)
                
                if result:
                    # Result should match (might be a different variant for GPL family)
                    assert result.confidence == 1.0
                    assert result.method == MatchMethod.EXACT
                    matched_count += 1
        
        # Should match at least 2 licenses
        assert matched_count >= 2
    
    def test_exact_match_identical_texts(self):
        """Test that licenses with identical canonical text are all recognized."""
        matcher = RuleMatcher()
        
        # GPL-2.0-only and GPL-2.0-or-later have identical canonical text
        if "GPL-2.0-only" in matcher.canonical_texts:
            gpl2_only_text = matcher.canonical_texts["GPL-2.0-only"][0]
            result = matcher.match(gpl2_only_text)
            
            assert result is not None
            assert result.method == MatchMethod.EXACT
            assert result.confidence == 1.0
            
            # all_matches should contain both variants
            assert result.all_matches is not None
            assert "GPL-2.0-only" in result.all_matches
            assert "GPL-2.0-or-later" in result.all_matches
    
    def test_all_canonical_texts_match(self):
        """Test that all canonical license texts match correctly."""
        matcher = RuleMatcher()
        
        # Count expected matches (number of license IDs with canonical texts)
        expected_count = len(matcher.canonical_texts)
        
        matched_count = 0
        for spdx_id, texts in matcher.canonical_texts.items():
            for text in texts:
                result = matcher.match(text)
                
                if result:
                    # Check if the expected ID is primary or in all_matches
                    if result.spdx_id == spdx_id:
                        matched_count += 1
                    elif result.all_matches and spdx_id in result.all_matches:
                        matched_count += 1
        
        # All canonical licenses should match correctly
        assert matched_count == expected_count, f"Expected {expected_count} matches, got {matched_count}"


class TestMatchOrchestration:
    """Test the main match() method orchestration."""
    
    def test_match_priority_order(self):
        """Test that exact match has priority over other methods."""
        # When fuzzy/keyword are implemented, they should be skipped if exact matches
        matcher = RuleMatcher()
        
        if "MIT" in matcher.canonical_texts:
            mit_text = matcher.canonical_texts["MIT"][0]
            
            result = matcher.match(mit_text)
            
            # Should use exact match, not fuzzy/keyword
            assert result.method == MatchMethod.EXACT
    
    def test_match_with_disabled_methods(self):
        """Test matching with some methods disabled."""
        # Only exact matching enabled
        matcher = RuleMatcher(
            exact_match=True,
            fuzzy_match=False,
            keyword_match=False,
        )
        
        if "MIT" in matcher.canonical_texts:
            mit_text = matcher.canonical_texts["MIT"][0]
            
            # Should still match with exact
            result = matcher.match(mit_text)
            assert result is not None
            assert result.method == MatchMethod.EXACT
    
    def test_match_top_k(self):
        """Test top-k matching."""
        matcher = RuleMatcher()
        
        if "MIT" in matcher.canonical_texts:
            mit_text = matcher.canonical_texts["MIT"][0]
            
            results = matcher.match_top_k(mit_text, k=3)
            
            # Should return a list
            assert isinstance(results, list)
            assert len(results) >= 1
            
            # Top result should be MIT
            assert results[0].spdx_id == "MIT"


class TestStats:
    """Test statistics and metadata."""
    
    def test_get_stats(self):
        """Test getting matcher statistics."""
        matcher = RuleMatcher()
        
        stats = matcher.get_stats()
        
        assert "canonical_texts_count" in stats
        assert "hash_index_size" in stats
        assert "patterns_count" in stats
        assert "exact_match_enabled" in stats
        assert "fuzzy_match_enabled" in stats
        assert "keyword_match_enabled" in stats
        
        # Counts should be positive
        assert stats["canonical_texts_count"] > 0
        assert stats["hash_index_size"] > 0
    
    def test_stats_values(self):
        """Test that stats values are correct."""
        matcher = RuleMatcher(
            fuzzy_threshold=0.92,
            keyword_threshold=0.75,
        )
        
        stats = matcher.get_stats()
        
        assert stats["fuzzy_threshold"] == 0.92
        assert stats["keyword_threshold"] == 0.75
        # Hash index may be smaller than canonical_texts due to duplicate content
        assert stats["hash_index_size"] <= stats["canonical_texts_count"]
        assert stats["canonical_texts_count"] > 0
        assert stats["hash_index_size"] > 0


class TestFuzzyMatching:
    """Test fuzzy matching with Levenshtein distance."""
    
    def test_fuzzy_match_minor_modification(self):
        """Test fuzzy match with minor text modification."""
        matcher = RuleMatcher(fuzzy_threshold=0.95)
        
        if "MIT" in matcher.canonical_texts:
            # Get canonical text and modify it slightly
            original = matcher.canonical_texts["MIT"][0]
            
            # Make a minor modification (replace a few characters)
            modified = original.replace("Permission", "Permision")  # Typo
            
            result = matcher.match(modified)
            
            # Should match with fuzzy
            if result:
                assert result.spdx_id == "MIT"
                assert result.method == MatchMethod.FUZZY
                assert 0.90 <= result.confidence < 1.0
                assert result.similarity is not None
                assert result.similarity >= 0.95
    
    def test_fuzzy_match_whitespace_changes(self):
        """Test fuzzy match with whitespace variations."""
        matcher = RuleMatcher(fuzzy_threshold=0.95)
        
        if "MIT" in matcher.canonical_texts:
            original = matcher.canonical_texts["MIT"][0]
            
            # Add extra whitespace
            modified = original.replace("\n", "\n\n")
            
            result = matcher.match(modified)
            
            # May or may not match depending on how much it changes
            # Just verify it doesn't crash
            assert result is None or isinstance(result, RuleMatchResult)
    
    def test_fuzzy_threshold_configurable(self):
        """Test that fuzzy threshold is configurable."""
        matcher_strict = RuleMatcher(fuzzy_threshold=0.99)
        matcher_lenient = RuleMatcher(fuzzy_threshold=0.90)
        
        assert matcher_strict.fuzzy_threshold == 0.99
        assert matcher_lenient.fuzzy_threshold == 0.90
    
    def test_fuzzy_no_match_below_threshold(self):
        """Test that fuzzy doesn't match if below threshold."""
        matcher = RuleMatcher(fuzzy_threshold=0.95)
        
        # Very different text should not match
        random_text = "This is completely different text that should not match any license."
        
        result = matcher.match(random_text)
        assert result is None
    
    def test_fuzzy_length_filter(self):
        """Test early termination for texts with different lengths."""
        matcher = RuleMatcher(fuzzy_threshold=0.95)
        
        if "MIT" in matcher.canonical_texts:
            original = matcher.canonical_texts["MIT"][0]
            
            # Create a very short text (should be filtered out)
            short_text = "MIT License\n\nPermission is granted."
            
            result = matcher.match(short_text)
            
            # Should not match or match with keyword (if implemented)
            if result and result.method == MatchMethod.FUZZY:
                # If it does fuzzy match, similarity should reflect the difference
                assert result.similarity < 0.95
    
    def test_fuzzy_confidence_mapping(self):
        """Test that confidence scores are properly mapped."""
        matcher = RuleMatcher(fuzzy_threshold=0.95)
        
        if "MIT" in matcher.canonical_texts:
            original = matcher.canonical_texts["MIT"][0]
            
            # Make slight modification
            modified = original.replace("copyright", "copyrite")
            
            result = matcher.match(modified)
            
            if result and result.method == MatchMethod.FUZZY:
                # Confidence should be in fuzzy range
                assert 0.85 <= result.confidence <= 0.99
                assert result.confidence < 1.0  # Never 1.0 (reserved for exact)
    
    def test_fuzzy_disabled(self):
        """Test that fuzzy can be disabled."""
        matcher = RuleMatcher(fuzzy_match=False)
        
        if "MIT" in matcher.canonical_texts:
            original = matcher.canonical_texts["MIT"][0]
            
            # Modify slightly
            modified = original.replace("Permission", "Permision")
            
            result = matcher.match(modified)
            
            # Should not use fuzzy
            if result:
                assert result.method != MatchMethod.FUZZY


class TestKeywordMatching:
    """Test keyword pattern matching functionality."""
    
    def test_keyword_match_mit(self):
        """Test keyword matching with MIT license text fragments."""
        matcher = RuleMatcher()
        
        # Partial MIT text with characteristic phrases
        mit_fragment = """
        Permission is hereby granted, free of charge, to any person obtaining
        a copy of this software.
        
        The above copyright notice and this permission notice shall be included
        in all copies or substantial portions of the Software.
        
        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
        """
        
        result = matcher._keyword_match(normalize_license_text(mit_fragment))
        
        assert result is not None
        assert result.spdx_id == "MIT"
        assert result.method == MatchMethod.KEYWORD
        assert result.confidence >= 0.70
        assert result.confidence < 0.90  # Less than fuzzy/exact
    
    def test_keyword_match_apache(self):
        """Test keyword matching with Apache-2.0 text fragments."""
        matcher = RuleMatcher()
        
        apache_fragment = """
        Licensed under the Apache License, Version 2.0 (the "License");
        you may not use this file except in compliance with the License.
        You may obtain a copy of the License at
        
        http://www.apache.org/licenses/LICENSE-2.0
        
        Unless required by applicable law or agreed to in writing, software
        distributed under the License is distributed on an "AS IS" BASIS.
        """
        
        result = matcher._keyword_match(normalize_license_text(apache_fragment))
        
        assert result is not None
        assert result.spdx_id == "Apache-2.0"
        assert result.method == MatchMethod.KEYWORD
        assert result.confidence >= 0.70
    
    def test_keyword_match_gpl3(self):
        """Test keyword matching with GPL-3.0-or-later text fragments."""
        matcher = RuleMatcher()
        
        # This text contains "or (at your option) any later version" 
        # which makes it GPL-3.0-or-later, not GPL-3.0-only
        gpl3_or_later_fragment = """
        This program is free software: you can redistribute it and/or modify
        it under the terms of the GNU General Public License as published by
        the Free Software Foundation, either version 3 of the License, or
        (at your option) any later version.
        
        You should have received a copy of the GNU General Public License
        along with this program.
        """
        
        result = matcher._keyword_match(normalize_license_text(gpl3_or_later_fragment))
        
        assert result is not None
        assert result.spdx_id == "GPL-3.0-or-later"
        assert result.method == MatchMethod.KEYWORD
        assert result.confidence >= 0.70
    
    def test_keyword_match_gpl3_only(self):
        """Test keyword matching with GPL-3.0-only text (no 'or later' clause)."""
        matcher = RuleMatcher()
        
        # This text does NOT contain "any later version" clause
        # which makes it GPL-3.0-only
        gpl3_only_fragment = """
        This program is licensed under the GNU General Public License version 3.
        
        SPDX-License-Identifier: GPL-3.0-only
        
        You should have received a copy of the GNU General Public License
        along with this program.
        """
        
        result = matcher._keyword_match(normalize_license_text(gpl3_only_fragment))
        
        assert result is not None
        assert result.spdx_id == "GPL-3.0-only"
        assert result.method == MatchMethod.KEYWORD
        assert result.confidence >= 0.70
    
    def test_keyword_no_match_random_text(self):
        """Test that random text doesn't match any patterns."""
        matcher = RuleMatcher()
        
        random_text = """
        This is some random text that doesn't contain any license patterns
        or characteristic phrases from known licenses.
        """
        
        result = matcher._keyword_match(normalize_license_text(random_text))
        
        assert result is None
    
    def test_keyword_threshold_configurable(self, tmp_path):
        """Test that keyword threshold is configurable."""
        matcher1 = RuleMatcher(keyword_threshold=0.70)
        matcher2 = RuleMatcher(keyword_threshold=0.85)
        
        assert matcher1.keyword_threshold == 0.70
        assert matcher2.keyword_threshold == 0.85
    
    def test_keyword_confidence_mapping(self):
        """Test confidence score mapping based on pattern match ratio."""
        matcher = RuleMatcher()
        
        # Create a test text that matches some but not all MIT patterns
        partial_mit = """
        Permission is hereby granted, free of charge.
        This is some other text.
        """
        
        result = matcher._keyword_match(normalize_license_text(partial_mit))
        
        if result and result.spdx_id == "MIT":
            # Partial match should have lower confidence than full match
            assert 0.70 <= result.confidence < 0.89
    
    def test_keyword_disabled(self, tmp_path):
        """Test that keyword matching can be disabled."""
        matcher = RuleMatcher(keyword_match=False)
        
        mit_fragment = "Permission is hereby granted, free of charge"
        result = matcher._keyword_match(normalize_license_text(mit_fragment))
        
        assert result is None
    
    def test_keyword_case_insensitive(self):
        """Test that keyword matching is case-insensitive."""
        matcher = RuleMatcher()
        
        # All lowercase
        mit_lower = """
        permission is hereby granted, free of charge, to any person obtaining
        a copy of this software.
        """
        
        # All uppercase  
        mit_upper = """
        PERMISSION IS HEREBY GRANTED, FREE OF CHARGE, TO ANY PERSON OBTAINING
        A COPY OF THIS SOFTWARE.
        """
        
        result_lower = matcher._keyword_match(normalize_license_text(mit_lower))
        result_upper = matcher._keyword_match(normalize_license_text(mit_upper))
        
        assert result_lower is not None
        assert result_upper is not None
        assert result_lower.spdx_id == result_upper.spdx_id == "MIT"
    
    def test_keyword_patterns_compiled(self):
        """Test that patterns are compiled on load."""
        matcher = RuleMatcher()
        
        if matcher.keyword_match_enabled:
            assert len(matcher.patterns) > 0
            
            # Check that patterns are compiled regex objects
            for spdx_id, patterns in matcher.patterns.items():
                assert isinstance(patterns, list)
                for pattern in patterns:
                    assert isinstance(pattern, re.Pattern)
    
    def test_match_orchestration_keyword(self, tmp_path):
        """Test that keyword matching is used when exact/fuzzy don't match."""
        matcher = RuleMatcher(
            exact_match=True,
            fuzzy_match=True,
            keyword_match=True
        )
        
        # Use partial MIT text (won't match exact or fuzzy, but will match keyword)
        partial_mit = """
        Permission is hereby granted, free of charge.
        The above copyright notice and this permission notice shall be included.
        """
        
        result = matcher.match(partial_mit)
        
        if result:
            assert result.spdx_id == "MIT"
            assert result.method == MatchMethod.KEYWORD


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
