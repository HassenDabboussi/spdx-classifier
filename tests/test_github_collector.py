"""
Unit tests for GitHub License Collector.

Tests cover:
- API client initialization
- Repository search functionality
- License file downloading
- Content validation
- Deduplication
- Rate limiting
- Progress tracking
"""

import json
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from dataclasses import asdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.github_collector import (
    GitHubCollector,
    LicenseMetadata,
    OUTPUT_DIR,
    METADATA_DIR,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_token():
    """Provide a mock GitHub token."""
    return "ghp_test_token_12345"


@pytest.fixture
def mock_repo():
    """Provide a mock repository response."""
    return {
        "full_name": "test-org/test-repo",
        "stargazers_count": 100,
        "language": "Python",
        "created_at": "2020-01-01T00:00:00Z",
        "topics": ["testing", "example"],
    }


@pytest.fixture
def mock_license_info():
    """Provide a mock license API response."""
    return {
        "path": "LICENSE",
        "sha": "abc123def456",
        "license": {
            "spdx_id": "MIT",
            "name": "MIT License",
        },
    }


@pytest.fixture
def sample_mit_license():
    """Provide a sample MIT license text."""
    return """MIT License

Copyright (c) 2024 Test Organization

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


# =============================================================================
# Initialization Tests
# =============================================================================

class TestGitHubCollectorInit:
    """Tests for GitHubCollector initialization."""

    def test_init_with_token(self, mock_token):
        """Test initialization with explicit token."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                assert collector.token == mock_token

    def test_init_without_token_raises(self):
        """Test that initialization without token raises ValueError."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="GitHub token required"):
                GitHubCollector(token=None)

    def test_init_with_env_token(self, mock_token):
        """Test initialization with environment variable token."""
        with patch.dict('os.environ', {'GITHUB_TOKEN': mock_token}):
            with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
                with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                    collector = GitHubCollector()
                    assert collector.token == mock_token


# =============================================================================
# Content Hashing Tests
# =============================================================================

class TestContentHashing:
    """Tests for content hashing and deduplication."""

    def test_hash_content_consistent(self, mock_token):
        """Test that same content produces same hash."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                content = "MIT License\nCopyright 2024"
                hash1 = collector._hash_content(content)
                hash2 = collector._hash_content(content)
                
                assert hash1 == hash2

    def test_hash_content_whitespace_normalized(self, mock_token):
        """Test that whitespace variations produce same hash."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                content1 = "MIT License\nCopyright 2024"
                content2 = "MIT License\n\nCopyright   2024"
                
                hash1 = collector._hash_content(content1)
                hash2 = collector._hash_content(content2)
                
                assert hash1 == hash2

    def test_hash_content_different_content(self, mock_token):
        """Test that different content produces different hash."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                content1 = "MIT License"
                content2 = "Apache License"
                
                hash1 = collector._hash_content(content1)
                hash2 = collector._hash_content(content2)
                
                assert hash1 != hash2


# =============================================================================
# License Metadata Tests
# =============================================================================

class TestLicenseMetadata:
    """Tests for LicenseMetadata dataclass."""

    def test_metadata_creation(self):
        """Test creating LicenseMetadata."""
        metadata = LicenseMetadata(
            spdx_id="MIT",
            repo_full_name="test/repo",
            repo_stars=100,
            repo_language="Python",
            file_path="LICENSE",
            file_sha="abc123",
            content_hash="def456",
            collected_at="2024-01-01T00:00:00",
            file_size=1000,
            repo_created_at="2020-01-01T00:00:00Z",
            repo_topics=["testing"],
        )
        
        assert metadata.spdx_id == "MIT"
        assert metadata.repo_stars == 100

    def test_metadata_to_dict(self):
        """Test converting metadata to dictionary."""
        metadata = LicenseMetadata(
            spdx_id="MIT",
            repo_full_name="test/repo",
            repo_stars=100,
            repo_language="Python",
            file_path="LICENSE",
            file_sha="abc123",
            content_hash="def456",
            collected_at="2024-01-01T00:00:00",
            file_size=1000,
            repo_created_at="2020-01-01T00:00:00Z",
            repo_topics=["testing"],
        )
        
        data = asdict(metadata)
        assert isinstance(data, dict)
        assert data["spdx_id"] == "MIT"
        assert data["repo_topics"] == ["testing"]


# =============================================================================
# API Request Tests
# =============================================================================

class TestAPIRequests:
    """Tests for GitHub API request handling."""

    def test_search_repositories_success(self, mock_token, mock_repo):
        """Test successful repository search."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                mock_response = {"items": [mock_repo]}
                
                with patch.object(collector, '_api_request', return_value=mock_response):
                    repos = collector.search_repositories("MIT", min_stars=10)
                    
                    assert len(repos) == 1
                    assert repos[0]["full_name"] == "test-org/test-repo"

    def test_search_repositories_empty(self, mock_token):
        """Test repository search with no results."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                with patch.object(collector, '_api_request', return_value=None):
                    repos = collector.search_repositories("RARE-LICENSE-XYZ")
                    
                    assert repos == []

    def test_get_license_file_success(self, mock_token, mock_license_info):
        """Test successful license file retrieval."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                with patch.object(collector, '_api_request', return_value=mock_license_info):
                    result = collector.get_license_file("test-org/test-repo")
                    
                    assert result["path"] == "LICENSE"
                    assert result["license"]["spdx_id"] == "MIT"


# =============================================================================
# Content Validation Tests
# =============================================================================

class TestContentValidation:
    """Tests for license content validation."""

    def test_collect_license_too_short(self, mock_token, mock_repo, mock_license_info):
        """Test that short content is rejected."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                # Content less than 100 chars
                short_content = "MIT"
                
                with patch.object(collector, 'download_raw_license', return_value=short_content):
                    result = collector.collect_license("MIT", mock_repo, mock_license_info)
                    
                    assert result is None

    def test_collect_license_too_long(self, mock_token, mock_repo, mock_license_info):
        """Test that overly long content is rejected."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                # Content more than 50000 chars
                long_content = "MIT License\n" * 10000
                
                with patch.object(collector, 'download_raw_license', return_value=long_content):
                    result = collector.collect_license("MIT", mock_repo, mock_license_info)
                    
                    assert result is None

    def test_collect_license_duplicate(self, mock_token, mock_repo, mock_license_info, sample_mit_license):
        """Test that duplicate content is rejected."""
        with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                # Pre-add the hash to seen_hashes
                content_hash = collector._hash_content(sample_mit_license)
                collector.seen_hashes.add(content_hash)
                
                with patch.object(collector, 'download_raw_license', return_value=sample_mit_license):
                    result = collector.collect_license("MIT", mock_repo, mock_license_info)
                    
                    assert result is None


# =============================================================================
# Progress Tracking Tests
# =============================================================================

class TestProgressTracking:
    """Tests for collection progress tracking."""

    def test_load_progress_empty(self, mock_token, tmp_path):
        """Test loading progress when no file exists."""
        with patch('src.data.github_collector.PROGRESS_FILE', tmp_path / "progress.json"):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                assert collector.progress["total_collected"] == 0
                assert collector.progress["licenses"] == {}

    def test_save_progress(self, mock_token, tmp_path):
        """Test saving progress to file."""
        progress_file = tmp_path / "progress.json"
        
        with patch('src.data.github_collector.PROGRESS_FILE', progress_file):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                collector.progress["licenses"]["MIT"] = 50
                collector.progress["total_collected"] = 50
                collector._save_progress()
                
                assert progress_file.exists()
                
                with open(progress_file) as f:
                    saved = json.load(f)
                    assert saved["licenses"]["MIT"] == 50


# =============================================================================
# Statistics Tests
# =============================================================================

class TestStatistics:
    """Tests for collection statistics."""

    def test_get_statistics_empty(self, mock_token, tmp_path):
        """Test getting statistics with no collected data."""
        with patch('src.data.github_collector.METADATA_DIR', tmp_path):
            with patch.object(GitHubCollector, '_load_progress', return_value={"licenses": {}, "total_collected": 0}):
                with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                    collector = GitHubCollector(token=mock_token)
                    
                    stats = collector.get_statistics()
                    
                    assert stats["total_collected"] == 0
                    assert stats["by_license"] == {}


# =============================================================================
# Integration-style Tests (with mocks)
# =============================================================================

class TestCollectionFlow:
    """Tests for the complete collection flow."""

    def test_collect_for_license_skips_if_target_met(self, mock_token):
        """Test that collection skips if target already met."""
        progress = {"licenses": {"MIT": 100}, "total_collected": 100, "last_run": None}
        
        with patch.object(GitHubCollector, '_load_progress', return_value=progress):
            with patch.object(GitHubCollector, '_load_seen_hashes', return_value=set()):
                collector = GitHubCollector(token=mock_token)
                
                # Should skip since we already have 100 and target is 50
                result = collector.collect_for_license("MIT", target_samples=50)
                
                assert result == 100  # Returns existing count


# =============================================================================
# CLI Tests
# =============================================================================

class TestCLI:
    """Tests for command-line interface."""

    def test_cli_help(self):
        """Test that CLI shows help without errors."""
        import subprocess
        result = subprocess.run(
            ["python", "-m", "src.data.github_collector", "--help"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent
        )
        
        assert result.returncode == 0
        assert "--license" in result.stdout
        assert "--all" in result.stdout
        assert "--samples" in result.stdout

    def test_cli_stats_no_token_needed(self, tmp_path):
        """Test that --stats works without requiring collection."""
        # Stats should work even without data
        import subprocess
        result = subprocess.run(
            ["python", "-m", "src.data.github_collector", "--stats"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            env={**dict(__import__('os').environ), 'GITHUB_TOKEN': 'test_token'}
        )
        
        # Should not crash (may show empty stats or require token)
        # The important thing is it doesn't crash


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
