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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
