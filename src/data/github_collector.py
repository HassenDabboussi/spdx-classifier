"""
GitHub License Collector for SPDX Classifier v2.0.0

Collects real-world LICENSE files from GitHub repositories to build a diverse 
training dataset for license classification.

Collection Strategy:
- Uses GitHub API with authentication (5,000 requests/hour)
- Filters: min 10 stars, no forks, real projects only
- Targets 50-500 samples per license
- Deduplicates using content hashing
- Rate limit aware with automatic backoff

Usage:
    python -m src.data.github_collector --license MIT --samples 100
    python -m src.data.github_collector --all --samples-per-license 50
"""

import os
import sys
import json
import time
import hashlib
import argparse
import logging
from pathlib import Path
from typing import Optional, List, Dict, Set
from datetime import datetime
from dataclasses import dataclass, asdict
import requests
from urllib.parse import quote

# Project imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import DATA_DIR, TARGET_SPDX_FILE

# Constants
GITHUB_API_BASE = "https://api.github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"

# Output directories
OUTPUT_DIR = DATA_DIR / "raw" / "licenses" / "github_collected"
METADATA_DIR = DATA_DIR / "processed" / "github_metadata"
PROGRESS_FILE = DATA_DIR / "processed" / "collection_progress.json"

# Rate limiting
REQUESTS_PER_HOUR = 5000
REQUEST_DELAY = 0.75  # seconds between requests (safe margin)

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(DATA_DIR / "github_collection.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class LicenseMetadata:
    """Metadata for a collected license file."""
    spdx_id: str
    repo_full_name: str
    repo_stars: int
    repo_language: str
    file_path: str
    file_sha: str
    content_hash: str
    collected_at: str
    file_size: int
    repo_created_at: str
    repo_topics: List[str]


class GitHubCollector:
    """Collects LICENSE files from GitHub repositories."""
    
    def __init__(self, token: Optional[str] = None):
        self.token = token or os.environ.get("GITHUB_TOKEN")
        if not self.token:
            raise ValueError(
                "GitHub token required. Set GITHUB_TOKEN environment variable "
                "or pass token to constructor."
            )
        
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"token {self.token}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "SPDX-Classifier-DataCollector/2.0"
        })
        
        # Create output directories
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        METADATA_DIR.mkdir(parents=True, exist_ok=True)
        
        # Load progress and seen hashes
        self.progress = self._load_progress()
        self.seen_hashes: Set[str] = self._load_seen_hashes()
        
        # Rate limiting state
        self.request_count = 0
        self.last_request_time = 0
        
    def _load_progress(self) -> Dict:
        """Load collection progress from file."""
        if PROGRESS_FILE.exists():
            with open(PROGRESS_FILE) as f:
                return json.load(f)
        return {"licenses": {}, "total_collected": 0, "last_run": None}
    
    def _save_progress(self):
        """Save collection progress to file."""
        self.progress["last_run"] = datetime.now().isoformat()
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def _load_seen_hashes(self) -> Set[str]:
        """Load content hashes of already collected files."""
        hashes = set()
        for license_dir in OUTPUT_DIR.iterdir():
            if license_dir.is_dir():
                for file in license_dir.glob("*.txt"):
                    content = file.read_text(encoding='utf-8', errors='ignore')
                    hashes.add(self._hash_content(content))
        logger.info(f"Loaded {len(hashes)} existing content hashes")
        return hashes
    
    def _hash_content(self, content: str) -> str:
        """Create hash of license content for deduplication."""
        # Normalize whitespace for comparison
        normalized = ' '.join(content.split())
        return hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]
    
    def _rate_limit(self):
        """Implement rate limiting between API requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < REQUEST_DELAY:
            time.sleep(REQUEST_DELAY - elapsed)
        self.last_request_time = time.time()
        self.request_count += 1
    
    def _check_rate_limit(self):
        """Check and handle GitHub API rate limits."""
        self._rate_limit()
        response = self.session.get(f"{GITHUB_API_BASE}/rate_limit")
        if response.status_code == 200:
            data = response.json()
            remaining = data["resources"]["search"]["remaining"]
            reset_time = data["resources"]["search"]["reset"]
            
            if remaining < 5:
                wait_time = reset_time - time.time() + 5
                logger.warning(f"Rate limit nearly exhausted. Waiting {wait_time:.0f}s...")
                time.sleep(max(0, wait_time))
    
    def _spdx_match(self, target_spdx: str, detected_spdx: str) -> bool:
        """Check if detected SPDX matches target, with flexibility for variants."""
        if not detected_spdx:
            return False
        
        # Exact match
        if detected_spdx == target_spdx:
            return True
        
        # Normalize both for comparison
        target_base = target_spdx.replace("-only", "").replace("-or-later", "")
        detected_base = detected_spdx.replace("-only", "").replace("-or-later", "")
        
        # Match if base license is the same (e.g., GPL-3.0-only matches GPL-3.0-or-later)
        if target_base == detected_base:
            return True
        
        # Handle GitHub's slightly different naming
        # GitHub sometimes returns without the suffix entirely
        if detected_spdx == target_base:
            return True
        
        return False

    def _api_request(self, url: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make a rate-limited API request."""
        self._rate_limit()
        
        try:
            response = self.session.get(url, params=params)
            
            # Handle rate limiting
            if response.status_code == 403:
                if "rate limit" in response.text.lower():
                    reset_time = int(response.headers.get("X-RateLimit-Reset", 0))
                    wait_time = max(reset_time - time.time(), 60) + 5
                    logger.warning(f"Rate limited. Waiting {wait_time:.0f}s...")
                    time.sleep(wait_time)
                    return self._api_request(url, params)  # Retry
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return None
    
    # Mapping from SPDX IDs to GitHub license keys
    # GitHub uses its own license identifiers that differ from SPDX
    SPDX_TO_GITHUB = {
        # GPL family
        "GPL-2.0-only": "gpl-2.0",
        "GPL-2.0-or-later": "gpl-2.0",
        "GPL-3.0-only": "gpl-3.0",
        "GPL-3.0-or-later": "gpl-3.0",
        "LGPL-2.1-only": "lgpl-2.1",
        "LGPL-2.1-or-later": "lgpl-2.1",
        "LGPL-3.0-only": "lgpl-3.0",
        "LGPL-3.0-or-later": "lgpl-3.0",
        "AGPL-3.0-only": "agpl-3.0",
        "AGPL-3.0-or-later": "agpl-3.0",
        # BSD family
        "BSD-2-Clause": "bsd-2-clause",
        "BSD-3-Clause": "bsd-3-clause",
        "BSD-1-Clause": "bsd-3-clause",  # Fallback, GitHub doesn't have 1-clause
        "0BSD": "0bsd",
        # MIT variants
        "MIT": "mit",
        "MIT-0": "mit-0",
        # Apache
        "Apache-2.0": "apache-2.0",
        # Mozilla
        "MPL-2.0": "mpl-2.0",
        "MPL-1.1": "mpl-2.0",  # Fallback to 2.0
        # Other common
        "ISC": "isc",
        "Unlicense": "unlicense",
        "CC0-1.0": "cc0-1.0",
        "CC-BY-4.0": "cc-by-4.0",
        "CC-BY-SA-4.0": "cc-by-sa-4.0",
        "CC-BY-3.0": "cc-by-4.0",  # Fallback
        "Zlib": "zlib",
        "BSL-1.0": "bsl-1.0",
        "EPL-2.0": "epl-2.0",
        "EPL-1.0": "epl-2.0",  # Fallback
        "Artistic-2.0": "artistic-2.0",
        "Python-2.0": "python-2.0",
        "PostgreSQL": "postgresql",
        "OFL-1.1": "ofl-1.1",
        "WTFPL": "wtfpl",
        "AFL-3.0": "afl-3.0",
        "OSL-3.0": "osl-3.0",
        "EUPL-1.2": "eupl-1.2",
        "EUPL-1.1": "eupl-1.1",
        "CDDL-1.0": "cddl-1.0",
        "CDDL-1.1": "cddl-1.0",  # Fallback
        "CPL-1.0": "cpl-1.0",
        "MS-PL": "ms-pl",
    }

    def search_repositories(
        self, 
        license_spdx: str, 
        min_stars: int = 10,
        page: int = 1,
        per_page: int = 100
    ) -> List[Dict]:
        """Search for repositories with a specific license."""
        
        # Use mapping or fall back to lowercase conversion
        license_query = self.SPDX_TO_GITHUB.get(
            license_spdx, 
            license_spdx.lower().replace("-only", "").replace("-or-later", "")
        )
        
        query = f"license:{license_query} stars:>={min_stars} fork:false"
        
        params = {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "page": page,
            "per_page": per_page
        }
        
        result = self._api_request(f"{GITHUB_API_BASE}/search/repositories", params)
        
        if result:
            return result.get("items", [])
        return []
    
    def get_license_file(self, repo_full_name: str) -> Optional[Dict]:
        """Get the LICENSE file from a repository."""
        result = self._api_request(f"{GITHUB_API_BASE}/repos/{repo_full_name}/license")
        return result
    
    def download_raw_license(self, repo_full_name: str, file_path: str, branch: str = "main") -> Optional[str]:
        """Download raw LICENSE file content."""
        # Try main branch first, then master
        for b in [branch, "master", "HEAD"]:
            url = f"{GITHUB_RAW_BASE}/{repo_full_name}/{b}/{file_path}"
            self._rate_limit()
            
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    return response.text
            except:
                continue
        
        return None
    
    def collect_license(
        self, 
        spdx_id: str, 
        repo: Dict,
        license_info: Dict
    ) -> Optional[LicenseMetadata]:
        """Collect a single license file from a repository."""
        
        repo_name = repo["full_name"]
        
        # Get license file path
        file_path = license_info.get("path", "LICENSE")
        
        # Download content
        content = self.download_raw_license(repo_name, file_path)
        if not content:
            logger.debug(f"Could not download license from {repo_name}")
            return None
        
        # Check for duplicates
        content_hash = self._hash_content(content)
        if content_hash in self.seen_hashes:
            logger.debug(f"Duplicate content from {repo_name}")
            return None
        
        # Validate content (basic checks)
        if len(content) < 100:  # Too short
            logger.debug(f"License too short from {repo_name}")
            return None
        if len(content) > 50000:  # Too long (probably not a license)
            logger.debug(f"License too long from {repo_name}")
            return None
        
        # Save license file
        license_dir = OUTPUT_DIR / spdx_id
        license_dir.mkdir(exist_ok=True)
        
        # Create safe filename
        safe_name = repo_name.replace("/", "_").replace("\\", "_")
        file_name = f"{safe_name}_{content_hash[:8]}.txt"
        file_path_out = license_dir / file_name
        
        with open(file_path_out, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # Mark as seen
        self.seen_hashes.add(content_hash)
        
        # Create metadata
        metadata = LicenseMetadata(
            spdx_id=spdx_id,
            repo_full_name=repo_name,
            repo_stars=repo.get("stargazers_count", 0),
            repo_language=repo.get("language", "Unknown"),
            file_path=file_path,
            file_sha=license_info.get("sha", ""),
            content_hash=content_hash,
            collected_at=datetime.now().isoformat(),
            file_size=len(content),
            repo_created_at=repo.get("created_at", ""),
            repo_topics=repo.get("topics", [])
        )
        
        # Save metadata
        metadata_file = METADATA_DIR / f"{spdx_id}.jsonl"
        with open(metadata_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(metadata)) + "\n")
        
        return metadata
    
    def collect_for_license(
        self, 
        spdx_id: str, 
        target_samples: int = 100,
        min_stars: int = 10
    ) -> int:
        """Collect license samples for a specific SPDX ID."""
        
        logger.info(f"Collecting samples for {spdx_id} (target: {target_samples})")
        
        # Check existing progress
        existing = self.progress["licenses"].get(spdx_id, 0)
        if existing >= target_samples:
            logger.info(f"Already have {existing} samples for {spdx_id}, skipping")
            return existing
        
        collected = existing
        page = 1
        max_pages = 10  # GitHub limits to 1000 results
        
        while collected < target_samples and page <= max_pages:
            self._check_rate_limit()
            
            repos = self.search_repositories(spdx_id, min_stars, page)
            if not repos:
                logger.warning(f"No more repos found for {spdx_id} at page {page}")
                break
            
            for repo in repos:
                if collected >= target_samples:
                    break
                
                # Get license info
                license_info = self.get_license_file(repo["full_name"])
                if not license_info:
                    continue
                
                # Verify SPDX ID matches (with flexibility for GPL variants)
                detected_spdx = license_info.get("license", {}).get("spdx_id", "")
                if not self._spdx_match(spdx_id, detected_spdx):
                    continue
                
                # Collect the license
                metadata = self.collect_license(spdx_id, repo, license_info)
                if metadata:
                    collected += 1
                    logger.info(
                        f"[{spdx_id}] {collected}/{target_samples} - "
                        f"{repo['full_name']} ({repo['stargazers_count']} stars)"
                    )
            
            page += 1
        
        # Update progress
        self.progress["licenses"][spdx_id] = collected
        self.progress["total_collected"] = sum(self.progress["licenses"].values())
        self._save_progress()
        
        return collected
    
    # Licenses where GitHub uses the same key for -only and -or-later variants
    # We only collect one variant to avoid duplicate content
    GPL_VARIANTS = {
        # Map -only to -or-later (we prefer -or-later as it's collected first)
        "GPL-2.0-only": "GPL-2.0-or-later",
        "GPL-3.0-only": "GPL-3.0-or-later",
        "LGPL-2.1-only": "LGPL-2.1-or-later",
        "LGPL-3.0-only": "LGPL-3.0-or-later",
        "AGPL-3.0-only": "AGPL-3.0-or-later",
    }

    def collect_all(
        self, 
        target_samples_per_license: int = 50,
        min_stars: int = 10
    ):
        """Collect samples for all target licenses."""
        
        # Load target licenses
        with open(TARGET_SPDX_FILE) as f:
            target_licenses = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Starting collection for {len(target_licenses)} licenses")
        logger.info(f"Target: {target_samples_per_license} samples each")
        
        total_collected = 0
        skipped_variants = []

        for i, spdx_id in enumerate(target_licenses, 1):
            # Skip -only variants if -or-later was already collected
            # GitHub doesn't distinguish between them, so we'd get duplicates
            if spdx_id in self.GPL_VARIANTS:
                or_later_id = self.GPL_VARIANTS[spdx_id]
                if self.progress["licenses"].get(or_later_id, 0) > 0:
                    logger.info(f"\n{'='*60}")
                    logger.info(f"Skipping {spdx_id} - using {or_later_id} samples instead")
                    logger.info(f"(GitHub doesn't distinguish -only from -or-later)")
                    logger.info(f"{'='*60}")
                    skipped_variants.append((spdx_id, or_later_id))
                    continue
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing {i}/{len(target_licenses)}: {spdx_id}")
            logger.info(f"{'='*60}")
            
            try:
                count = self.collect_for_license(
                    spdx_id, 
                    target_samples_per_license, 
                    min_stars
                )
                total_collected += count
                logger.info(f"Collected {count} samples for {spdx_id}")
            except Exception as e:
                logger.error(f"Error collecting {spdx_id}: {e}")
                continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"COLLECTION COMPLETE")
        logger.info(f"Total samples collected: {total_collected}")
        if skipped_variants:
            logger.info(f"Skipped {len(skipped_variants)} -only variants (using -or-later instead):")
            for only, or_later in skipped_variants:
                logger.info(f"  {only} -> {or_later}")
        logger.info(f"{'='*60}")
        
        return self.progress
    
    def get_statistics(self) -> Dict:
        """Get collection statistics."""
        stats = {
            "total_collected": 0,
            "by_license": {},
            "by_language": {},
            "avg_stars": 0
        }
        
        total_stars = 0
        count = 0
        
        for metadata_file in METADATA_DIR.glob("*.jsonl"):
            spdx_id = metadata_file.stem
            samples = []
            
            with open(metadata_file) as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
            
            stats["by_license"][spdx_id] = len(samples)
            stats["total_collected"] += len(samples)
            
            for sample in samples:
                total_stars += sample.get("repo_stars", 0)
                count += 1
                
                lang = sample.get("repo_language", "Unknown")
                stats["by_language"][lang] = stats["by_language"].get(lang, 0) + 1
        
        if count > 0:
            stats["avg_stars"] = total_stars / count
        
        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Collect LICENSE files from GitHub repositories"
    )
    parser.add_argument(
        "--license", "-l",
        help="Specific SPDX license ID to collect"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Collect for all target licenses"
    )
    parser.add_argument(
        "--samples", "-n",
        type=int,
        default=50,
        help="Number of samples to collect per license (default: 50)"
    )
    parser.add_argument(
        "--min-stars",
        type=int,
        default=10,
        help="Minimum repository stars (default: 10)"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show collection statistics"
    )
    parser.add_argument(
        "--token", "-t",
        help="GitHub personal access token (or set GITHUB_TOKEN env var)"
    )
    
    args = parser.parse_args()
    
    if args.stats:
        collector = GitHubCollector(args.token)
        stats = collector.get_statistics()
        print("\n=== Collection Statistics ===")
        print(f"Total collected: {stats['total_collected']}")
        print(f"Average stars: {stats['avg_stars']:.1f}")
        print("\nBy license:")
        for spdx_id, count in sorted(stats["by_license"].items()):
            print(f"  {spdx_id}: {count}")
        print("\nTop languages:")
        for lang, count in sorted(
            stats["by_language"].items(), 
            key=lambda x: -x[1]
        )[:10]:
            print(f"  {lang}: {count}")
        return
    
    if not args.license and not args.all:
        parser.print_help()
        print("\nError: Specify --license or --all")
        sys.exit(1)
    
    try:
        collector = GitHubCollector(args.token)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    if args.all:
        collector.collect_all(args.samples, args.min_stars)
    else:
        collector.collect_for_license(args.license, args.samples, args.min_stars)


if __name__ == "__main__":
    main()
