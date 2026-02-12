#!/usr/bin/env python3
"""
wikipedia_pipeline.py

Full pipeline to analyze top N Wikipedia articles by pageviews within specified categories.

Usage:
  python wikipedia_pipeline.py [israel|ukraine|deutsche_politik]

Outputs:
  - data_<topic>/collected_articles.csv (all articles from categories)
  - data_<topic>/pageviews_cache.csv (cached pageview data)
  - data_<topic>/top100_ranked.csv (top articles by pageviews)
  - data_<topic>/analysis_results.csv (final metrics for all articles)
  - articles/<title>/* (individual article forensics)
"""

import sys
import os
import re
import time
import json
import csv
import urllib.parse
from pathlib import Path
from typing import List, Dict, Set, Any
import requests
import pandas as pd
from tqdm import tqdm
from collections import Counter

# Import the forensics module
try:
    from wiki_surviving_share import (
        ArticleProvenance, 
        wikitext_to_text,
        sanitize_filename,
        WIKI_API_ENDPOINT,
        USER_AGENT,
        FROM_EMAIL,
        set_topic_config
    )
    import wiki_surviving_share
except ImportError:
    print("ERROR: Could not import wiki_surviving_share.py")
    print("Make sure wiki_surviving_share.py is in the same directory")
    sys.exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Parse command line argument
if len(sys.argv) < 2:
    print("Usage: python wikipedia_pipeline.py [israel|ukraine|deutsche_politik]")
    sys.exit(1)

TOPIC = sys.argv[1].lower()

if TOPIC not in ["israel", "ukraine", "deutsche_politik"]:
    print(f"Error: Invalid topic '{TOPIC}'. Must be one of: israel, ukraine, deutsche_politik")
    sys.exit(1)

# Set output directory based on topic
OUTDIR = Path(f"data_{TOPIC}")
OUTDIR.mkdir(parents=True, exist_ok=True)

# Load categories from text file
CATEGORIES_FILE = Path(f"inputs/categories_{TOPIC}.txt")
if not CATEGORIES_FILE.exists():
    print(f"Error: Categories file '{CATEGORIES_FILE}' not found!")
    sys.exit(1)

with open(CATEGORIES_FILE, 'r', encoding='utf-8') as f:
    CATEGORIES = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]

# Load forced articles if file exists
FORCED_ARTICLES_FILE = Path(f"inputs/forced_articles_{TOPIC}.txt")
if FORCED_ARTICLES_FILE.exists():
    with open(FORCED_ARTICLES_FILE, 'r', encoding='utf-8') as f:
        FORCED_ARTICLES = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
else:
    FORCED_ARTICLES = []

# Topic-specific configurations
TOPIC_CONFIGS = {
    "israel": {
        "start_timestamp": "2023-10-07T00:00:00Z",
        "end_timestamp": "2025-11-30T00:00:00Z",
        "pageviews_start": "20231007",
        "pageviews_end": "20251130",
        "top_n_articles": 100,
        "project": "de.wikipedia"
    },
    "ukraine": {
        "start_timestamp": "2022-02-24T00:00:00Z",
        "end_timestamp": "2025-11-30T00:00:00Z",
        "pageviews_start": "20220224",
        "pageviews_end": "20251130",
        "top_n_articles": 15,
        "project": "de.wikipedia"
    },
    "deutsche_politik": {
        "start_timestamp": "2023-10-07T00:00:00Z",
        "end_timestamp": "2025-11-30T00:00:00Z",
        "pageviews_start": "20231007",
        "pageviews_end": "20251130",
        "top_n_articles": 15,
        "project": "de.wikipedia"
    }
}

# Load configuration for selected topic
config = TOPIC_CONFIGS[TOPIC]
START_TIMESTAMP = config["start_timestamp"]
END_TIMESTAMP = config["end_timestamp"]
PAGEVIEWS_START = config["pageviews_start"]
PAGEVIEWS_END = config["pageviews_end"]
TOP_N_ARTICLES = config["top_n_articles"]
PROJECT = config["project"]

wiki_api_endpoint_map = {
    "israel": "https://en.wikipedia.org/w/api.php",
    "ukraine": "https://en.wikipedia.org/w/api.php",
    "deutsche_politik": "https://de.wikipedia.org/w/api.php"
}

API = wiki_api_endpoint_map[TOPIC]
set_topic_config(TOPIC, {
    'api_endpoint': API,
    'project': PROJECT,
    'output_dir': OUTDIR / "articles"  
})

# Analysis parameters
MINOR_EDIT_THRESHOLD = 5  # bytes

# API endpoints
API = wiki_api_endpoint_map[TOPIC]
PAGEVIEWS_BASE = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
ACCESS = "all-access"
AGENT = "user"
GRANULARITY = "daily"

# Output files
RESULTS_CSV = OUTDIR / "analysis_results.csv"
COLLECTED_CSV = OUTDIR / "collected_articles.csv"
PAGEVIEWS_CACHE_CSV = OUTDIR / "pageviews_cache.csv"
TOP_RANKED_CSV = OUTDIR / "top100_ranked.csv"
EDITOR_RANKINGS_CSV = OUTDIR / "top100_editor_rankings.csv"

# Rate limiting
SLEEP_API = 0.1
SLEEP_PV = 0.05

# Session setup
session = requests.Session()
session.headers.update({
    "User-Agent": USER_AGENT,
    "From": FROM_EMAIL
})


# ============================================================================
# CATEGORY COLLECTION
# ============================================================================

def get_category_members(category: str) -> Set[str]:
    """Return set of article titles (namespace 0) directly in the given category."""
    print(f"  Fetching articles from: Kategorie:{category}", flush=True)
    arts = set()
    cont = None
    while True:
        params = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": f"Kategorie:{category}",
            "cmnamespace": "0",
            "cmlimit": "500",
        }
        if cont:
            params.update(cont)
        r = session.get(API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        for m in data.get("query", {}).get("categorymembers", []):
            arts.add(m["title"])
        if "continue" in data:
            cont = data["continue"]
            time.sleep(SLEEP_API)
        else:
            break
    print(f"    Found {len(arts)} articles", flush=True)
    return arts


def collect_articles(categories: List[str], forced_articles: List[str] = None, 
                     force_refresh: bool = False) -> List[str]:
    """Collect all articles from specified categories and add forced articles."""
    OUTDIR.mkdir(parents=True, exist_ok=True)
    
    forced_articles = forced_articles or []
    
    # Check cache
    if not force_refresh and COLLECTED_CSV.exists():
        print(f"\n✓ Loading cached article collection from {COLLECTED_CSV}", flush=True)
        df = pd.read_csv(COLLECTED_CSV, encoding="utf-8-sig")
        articles = df['title'].tolist()
        
        # Add forced articles if not already present
        articles_set = set(articles)
        added_forced = []
        for fa in forced_articles:
            if fa not in articles_set:
                added_forced.append(fa)
                articles_set.add(fa)
        
        if added_forced:
            print(f"  Adding {len(added_forced)} forced articles:", flush=True)
            for fa in added_forced:
                print(f"    + {fa}", flush=True)
            
            # Combine and sort all articles
            articles = sorted(articles_set)
            
            # Re-save with forced articles included
            with open(COLLECTED_CSV, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["title"])
                for a in articles:
                    w.writerow([a])
            print(f"  Updated cache with forced articles", flush=True)
        else:
            print(f"  No forced articles to add (all already present)", flush=True)
        
        print(f"  Total articles: {len(articles)}", flush=True)
        return sorted(articles_set)
    
    print("\nCollecting articles from categories...", flush=True)
    all_articles = set()
    for cat in categories:
        try:
            arts = get_category_members(cat)
            all_articles |= arts
        except Exception as e:
            print(f"  Error for category {cat}: {e}", flush=True)
        time.sleep(SLEEP_API)
    
    # Add forced articles
    if forced_articles:
        print(f"\nAdding {len(forced_articles)} forced articles...", flush=True)
        for fa in forced_articles:
            if fa not in all_articles:
                print(f"  + {fa}", flush=True)
                all_articles.add(fa)
            else:
                print(f"  ✓ {fa} (already in categories)", flush=True)
    
    articles = sorted(all_articles)
    
    # Save to cache
    with open(COLLECTED_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["title"])
        for a in articles:
            w.writerow([a])
    
    print(f"✓ Collected {len(articles)} unique articles", flush=True)
    return articles


# ============================================================================
# PAGEVIEWS RANKING
# ============================================================================

def load_pageviews_cache() -> Dict[str, int]:
    """Load cached pageviews if available."""
    if PAGEVIEWS_CACHE_CSV.exists():
        try:
            df = pd.read_csv(PAGEVIEWS_CACHE_CSV, encoding="utf-8-sig")
            print(f"✓ Loaded pageviews cache with {len(df)} entries", flush=True)
            return df.set_index('title')['pageviews'].to_dict()
        except Exception as e:
            print(f"Warning: Could not load pageviews cache: {e}", flush=True)
    return {}


def save_pageviews_cache(pageviews_dict: Dict[str, int]):
    """Save pageviews to cache file."""
    df = pd.DataFrame([
        {"title": title, "pageviews": views} 
        for title, views in pageviews_dict.items()
    ])
    df.to_csv(PAGEVIEWS_CACHE_CSV, index=False, encoding="utf-8-sig")
    print(f"✓ Saved pageviews cache with {len(df)} entries", flush=True)


def get_pageviews_sum(title: str, start_date: str, end_date: str) -> int:
    """Return sum of pageviews for a title between start_date and end_date."""
    art = urllib.parse.quote(title.replace(' ', '_'), safe='')
    url = f"{PAGEVIEWS_BASE}/{PROJECT}/{ACCESS}/{AGENT}/{art}/{GRANULARITY}/{start_date}/{end_date}"
    try:
        r = session.get(url, timeout=30)
    except Exception:
        return 0
    if r.status_code == 404:
        return 0
    try:
        data = r.json()
    except (requests.exceptions.JSONDecodeError, ValueError):
        return 0
    items = data.get("items", [])
    return sum(item.get("views", 0) for item in items)


def rank_by_pageviews(titles: List[str], start_date: str, end_date: str, 
                     top_n: int = TOP_N_ARTICLES, refresh_cache: bool = False) -> pd.DataFrame:
    """Fetches pageviews, ranks articles, and returns a DataFrame of the top_n titles."""
    pageviews_cache = {} if refresh_cache else load_pageviews_cache()
    
    data = []
    cache_hits = 0
    cache_misses = 0
    
    print("\nRanking articles by pageviews...", flush=True)
    if refresh_cache:
        print("  (Refreshing cache - ignoring existing data)", flush=True)
    
    for title in tqdm(titles, desc="Fetching pageviews"):
        if not refresh_cache and title in pageviews_cache:
            views = pageviews_cache[title]
            cache_hits += 1
        else:
            views = get_pageviews_sum(title, start_date, end_date)
            pageviews_cache[title] = views
            cache_misses += 1
            time.sleep(SLEEP_PV)
        
        data.append({"title": title, "pageviews": views})
    
    print(f"  Cache hits: {cache_hits}, Cache misses: {cache_misses}", flush=True)
    
    # Save updated cache
    if cache_misses > 0 or refresh_cache:
        save_pageviews_cache(pageviews_cache)
    
    df = pd.DataFrame(data)
    df = df[df['pageviews'] > 0] 
    df = df.sort_values(by="pageviews", ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)
    
    top_df = df.head(top_n)
    
    # Save top articles
    top_df.to_csv(TOP_RANKED_CSV, index=False, encoding="utf-8-sig")
    print(f"✓ Saved top {top_n} articles to {TOP_RANKED_CSV}", flush=True)
    
    return top_df


# ============================================================================
# FORENSIC ANALYSIS
# ============================================================================

def fetch_revisions_metadata(title: str, start_ts: str, end_ts: str) -> List[Dict[str, Any]]:
    """Fetch revision metadata (without content) for edit statistics."""
    print(f"  Fetching revision metadata for: {title}", flush=True)
    
    revisions = []
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "titles": title,
        "rvprop": "ids|timestamp|user|size|comment|flags",
        "rvlimit": "max",
        "rvstart": start_ts,
        "rvend": end_ts,
        "rvdir": "newer",
        "formatversion": "2",
    }
    
    cont = {}
    while True:
        q = dict(params)
        q.update(cont)
        
        resp = session.get(API, params=q, timeout=60)
        if not resp.ok:
            time.sleep(1)
            continue
        
        data = resp.json()
        pages = data.get("query", {}).get("pages", [])
        
        if pages:
            page = pages[0]
            batch = page.get("revisions", []) or []
            revisions.extend(batch)
        
        if "continue" in data:
            cont = data["continue"]
            time.sleep(SLEEP_API)
        else:
            break
    
    return revisions


def get_article_creator(title: str) -> tuple:
    """Get the creator and creation date of an article."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "titles": title,
        "rvprop": "user|timestamp",
        "rvlimit": "1",
        "rvdir": "newer",
        "formatversion": "2",
    }
    
    try:
        resp = session.get(API, params=params, timeout=30)
        data = resp.json()
        pages = data.get("query", {}).get("pages", [])
        if pages and pages[0].get("revisions"):
            first_rev = pages[0]["revisions"][0]
            return first_rev.get("user", "Unknown"), first_rev.get("timestamp", "Unknown")
    except Exception:
        pass
    
    return "Unknown", "Unknown"


def compute_edit_statistics(revisions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute edit-based statistics from revision metadata."""
    total_edits = len(revisions)
    
    # Count minor edits (size change < threshold)
    minor_edits = 0
    prev_size = None
    for rev in revisions:
        size = rev.get("size")
        if prev_size is not None and size is not None:
            if abs(size - prev_size) < MINOR_EDIT_THRESHOLD:
                minor_edits += 1
        prev_size = size
    
    # Count edits per editor
    editor_counts = Counter(rev.get("user", "Unknown") for rev in revisions)
    unique_editors = len(editor_counts)
    
    # Top editor shares (by edit count)
    top_editors = editor_counts.most_common(10)
    
    def safe_div(n, d): 
        return n / d if d else 0.0
    
    top1_edit_share = safe_div(top_editors[0][1], total_edits) if top_editors else 0.0
    top3_edit_share = safe_div(sum(c for _, c in top_editors[:3]), total_edits) if top_editors else 0.0
    top5_edit_share = safe_div(sum(c for _, c in top_editors[:5]), total_edits) if top_editors else 0.0
    top10_edit_share = safe_div(sum(c for _, c in top_editors[:10]), total_edits) if top_editors else 0.0
    
    edits_per_editor = safe_div(total_edits, unique_editors)
    
    return {
        "total_edits": total_edits,
        "minor_edits": minor_edits,
        "unique_editors": unique_editors,
        "edits_per_editor": edits_per_editor,
        "top1_edit_share": top1_edit_share,
        "top3_edit_share": top3_edit_share,
        "top5_edit_share": top5_edit_share,
        "top10_edit_share": top10_edit_share,
    }


def load_forensics_from_cache(title: str) -> Dict[str, Any]:
    """Load forensics results from existing persistence files."""
    import wiki_surviving_share  # Access the module's current OUTPUT_DIR
    article_dir = wiki_surviving_share.OUTPUT_DIR / sanitize_filename(title)
    print(f"  Checking cache at: {article_dir}", flush=True)
    summary_path = article_dir / "summary_metrics.json"
    user_stats_path = article_dir / "user_statistics.json"
    
    if not summary_path.exists() or not user_stats_path.exists():
        print(f"  ⚠ Cache not found", flush=True)
        return None
    
    try:
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)
        
        with open(user_stats_path, 'r', encoding='utf-8') as f:
            user_stats = json.load(f)
        
        # Verify timeframe matches
        if (summary.get('Start') != START_TIMESTAMP or 
            summary.get('End') != END_TIMESTAMP):
            return None
        
        # Extract what we need
        users = user_stats.get('users', [])
        top_users = sorted(users, key=lambda u: u['tokens_surviving'], reverse=True)
        
        total_surviving = sum(u['tokens_surviving'] for u in users)
        
        def safe_div(n, d): 
            return n / d if d else 0.0
        
        return {
            "top1_surviving_share": safe_div(top_users[0]['tokens_surviving'], total_surviving) if top_users else 0.0,
            "top3_surviving_share": safe_div(sum(u['tokens_surviving'] for u in top_users[:3]), total_surviving) if len(top_users) >= 3 else 0.0,
            "top5_surviving_share": safe_div(sum(u['tokens_surviving'] for u in top_users[:5]), total_surviving) if len(top_users) >= 5 else 0.0,
            "top10_surviving_share": safe_div(sum(u['tokens_surviving'] for u in top_users[:10]), total_surviving) if len(top_users) >= 10 else 0.0,
            "survived_text": summary.get('Survived_Text', 0.0),
            "top_contributors": [u['username'] for u in top_users[:5]],
            "n_total": summary.get('N_total', 0),
            "n_changed": summary.get('N_changed', 0),
            "rev_count": summary.get('rev_count', 0),
        }
    except Exception as e:
        print(f"    Warning: Error loading cache for {title}: {e}", flush=True)
        return None


def run_forensic_analysis(title: str, start_ts: str, end_ts: str) -> Dict[str, Any]:
    """Run full forensic analysis (calls the main forensics module)."""
    from wiki_surviving_share import compute_metrics_for_wikipedia_article
    
    print(f"  Running forensic analysis for: {title}", flush=True)
    
    try:
        metrics = compute_metrics_for_wikipedia_article(
            title, 
            start_ts, 
            end_ts,
            api_endpoint=API,
            resume=False,
            force_recompute=False
        )
        
        # Load detailed user stats
        article_dir = wiki_surviving_share.OUTPUT_DIR / sanitize_filename(title)
        user_stats_path = article_dir / "user_statistics.json"
        
        with open(user_stats_path, 'r', encoding='utf-8') as f:
            user_stats = json.load(f)
        
        users = user_stats.get('users', [])
        top_users = sorted(users, key=lambda u: u['tokens_surviving'], reverse=True)
        total_surviving = sum(u['tokens_surviving'] for u in users)
        
        def safe_div(n, d): 
            return n / d if d else 0.0
        
        return {
            "top1_surviving_share": safe_div(top_users[0]['tokens_surviving'], total_surviving) if top_users else 0.0,
            "top3_surviving_share": safe_div(sum(u['tokens_surviving'] for u in top_users[:3]), total_surviving) if len(top_users) >= 3 else 0.0,
            "top5_surviving_share": safe_div(sum(u['tokens_surviving'] for u in top_users[:5]), total_surviving) if len(top_users) >= 5 else 0.0,
            "top10_surviving_share": safe_div(sum(u['tokens_surviving'] for u in top_users[:10]), total_surviving) if len(top_users) >= 10 else 0.0,
            "survived_text": metrics.get('Survived_Text', 0.0),
            "top_contributors": [u['username'] for u in top_users[:5]],
            "n_total": metrics.get('N_total', 0),
            "n_changed": metrics.get('N_changed', 0),
            "rev_count": metrics.get('rev_count', 0),
        }
    except Exception as e:
        print(f"    ERROR during forensic analysis: {e}", flush=True)
        return None


def analyze_article(title: str, start_ts: str, end_ts: str) -> Dict[str, Any]:
    """Analyze a single article, using cache if available."""
    print(f"\nAnalyzing: {title}", flush=True)
    
    # Get creator info first to check if article was created after start date
    creator, creation_date = get_article_creator(title)
    
    # Check if article was created after start date
    created_after_start = False
    try:
        from datetime import datetime
        creation_dt = datetime.fromisoformat(creation_date.replace('Z', '+00:00'))
        start_dt = datetime.fromisoformat(start_ts.replace('Z', '+00:00'))
        if creation_dt > start_dt:
            created_after_start = True
    except Exception:
        pass
    
    # Try loading from cache first
    forensics = load_forensics_from_cache(title)
    if forensics:
        print(f"  ✓ Loaded forensics from cache", flush=True)
    else:
        forensics = run_forensic_analysis(title, start_ts, end_ts)
        if not forensics:
            return None
    
    # Get edit statistics (always fetch, as these are quick)
    revisions = fetch_revisions_metadata(title, start_ts, end_ts)
    edit_stats = compute_edit_statistics(revisions)
    
    # Set survived_text to None if article was created after start date
    survived_text = None if created_after_start else round(forensics["survived_text"], 2)
    
    # Combine all metrics
    result = {
        "title": title,
        "total_edits": edit_stats["total_edits"],
        "minor_edits": edit_stats["minor_edits"],
        "creator": creator,
        "creation_date": creation_date,
        "edits_per_editor": round(edit_stats["edits_per_editor"], 2),
        "top1_edit_share": round(edit_stats["top1_edit_share"], 2),
        "top3_edit_share": round(edit_stats["top3_edit_share"], 2),
        "top5_edit_share": round(edit_stats["top5_edit_share"], 2),
        "top10_edit_share": round(edit_stats["top10_edit_share"], 2),
        "top1_surviving_share": round(forensics["top1_surviving_share"], 2),
        "top3_surviving_share": round(forensics["top3_surviving_share"], 2),
        "top5_surviving_share": round(forensics["top5_surviving_share"], 2),
        "top10_surviving_share": round(forensics["top10_surviving_share"], 2),
        "survived_text": survived_text,
        "top_contributors": ", ".join(forensics["top_contributors"]),
        "n_total": forensics["n_total"],
        "n_changed": forensics["n_changed"],
    }
    
    return result


# ============================================================================
# EDITOR AGGREGATION
# ============================================================================

# --- Helper utilities -----------------------------------------------------------------

def normalize_editor_name(editor: str) -> str:
    """
    Normalize editor names to handle duplicates like 'Jayen466' and 'de>Jayen466'.
    Removes language prefixes like 'de>', 'en>', 'fr>' and trims whitespace.
    Leaves 'Anonymous' and falsy values untouched (returns as-is).
    """
    if not editor:
        return editor
    editor = editor.strip()
    if editor.lower() == 'anonymous':
        return editor
    # Remove language prefix pattern (e.g., 'de>', 'en>', 'fr>')
    normalized = re.sub(r'^[a-z]{2}>', '', editor, flags=re.IGNORECASE)
    return normalized

def calculate_gini_coefficient(values):
    """
    Compute Gini coefficient for a list of non-negative values.
    Returns 0 for all-equal (including all-zero) distributions.
    """
    vals = [v for v in values if v is not None and v >= 0]
    if not vals:
        return 0.0
    vals = sorted(vals)
    n = len(vals)
    if n == 1:
        return 0.0
    cumulative = 0.0
    for i, v in enumerate(vals, start=1):
        cumulative += i * v
    total = sum(vals)
    if total == 0:
        return 0.0
    gini = (2.0 * cumulative) / (n * total) - (n + 1) / n
    return max(0.0, min(1.0, gini))

# --- Wikipedia user metadata fetcher (adapt to your existing session/API setup) ------

SCHIEDSRICHTER_LIST = {
    "Ameisenigel", "Achim Raschka", "Wsm", "Langusto", "Icodense99",
    "DomenikaBo", "Icodense", "Emergency doc", "ThüringerChatte",
    "Altaripensis2", "Denis Barthel", "H7", "Falten-Jura",
    "Sophie Elisabeth", "Regionmontanus"
}

def get_user_info(username):
    """
    Fetch user information from the Wikipedia API.
    Returns a dict with: gender, highest_rank, is_schiedsrichter, is_checkuser, is_bot, global_edits
    If session or API not provided, returns basic defaults.
    """

    params = {
        "action": "query",
        "format": "json",
        "list": "users",
        "ususers": username,
        "usprop": "groups|gender|editcount"
    }

    try:
        response = session.get(API, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        users = data.get("query", {}).get("users", [])
        if not users:
            return None

        user = users[0]

        if "missing" in user:
            return {
                "highest_rank": "user",
                "is_schiedsrichter": False,
                "is_checkuser": False,
                "is_bot": False
            }

        groups = user.get("groups", [])

        # independent roles
        is_bot = "bot" in groups
        is_checkuser = "checkuser" in groups
        is_schiedsrichter = username in SCHIEDSRICHTER_LIST

        # hierarchical rank
        if "steward" in groups:
            highest_rank = "steward"
        elif "suppress" in groups:
            highest_rank = "oversight"
        elif "bureaucrat" in groups:
            highest_rank = "bureaucrat"
        elif "sysop" in groups:
            highest_rank = "sysop"
        elif "editor" in groups:
            highest_rank = "editor"
        elif "autoreview" in groups:
            highest_rank = "autoreview"
        else:
            highest_rank = "user"

    
        # Get gender (can be: male, female, unknown)
        gender = user.get("gender", "unknown")
        
        # Get global edit count
        editcount = user.get("editcount", 0)
        
        return {
            "gender": gender,
            "highest_rank": highest_rank,
            "is_schiedsrichter": is_schiedsrichter,
            "is_checkuser": is_checkuser,
            "is_bot": is_bot,
            "global_edits": editcount
        }
        
    except Exception as e:
        print(f"  Warning: Could not fetch info for {username}: {e}")
        return None


# --- Revised aggregate function --------------------------------------------------------

def aggregate_editor_statistics(ranked_df: pd.DataFrame, start_ts: str, end_ts: str,
                                MINOR_EDIT_THRESHOLD=MINOR_EDIT_THRESHOLD, session=None, API=None) -> pd.DataFrame:
    """
    Aggregate editor statistics across articles in ranked_df between start_ts and end_ts.
    Returns a DataFrame with additional metrics:
      - dominance_score (count of times editor ranked <= 3 across articles)
      - max_single_share (max share in any single article)
      - specialist_score (Gini of per-article contributions)
      - generalist_score ((1 - gini) * (num_articles / 10))
      - user metadata: gender, highest_rank, is_schiedsrichter, is_checkuser, is_bot, global_edits
    """
    import wiki_surviving_share
    editor_data = {}  # normalized_username -> aggregated stats

    for idx, row in ranked_df.iterrows():
        title = row['title']

        # Load per-article user statistics file
        article_dir = wiki_surviving_share.OUTPUT_DIR / sanitize_filename(title)
        user_stats_path = article_dir / "user_statistics.json"
        if not user_stats_path.exists():
            print(f"  Warning: No user statistics found for {title}", flush=True)
            continue

        try:
            with open(user_stats_path, 'r', encoding='utf-8') as f:
                user_stats = json.load(f)
        except Exception as e:
            print(f"  Warning: Could not load user stats for {title}: {e}", flush=True)
            continue

        users = user_stats.get('users', [])
        if not users:
            continue

        # Fetch revision metadata and count edits / minor edits (normalize usernames from revisions)
        revisions = fetch_revisions_metadata(title, start_ts, end_ts)

        # map normalized username -> counts for this article
        per_article_edits = Counter()
        per_article_minor_edits = Counter()
        prev_size = None
        for rev in revisions:
            raw_uname = rev.get("user", "Unknown")
            uname = normalize_editor_name(raw_uname)
            per_article_edits[uname] += 1

            size = rev.get("size")
            if prev_size is not None and size is not None:
                if abs(size - prev_size) < MINOR_EDIT_THRESHOLD:
                    per_article_minor_edits[uname] += 1
            prev_size = size

        # Collapse the `users` list by normalized username so duplicates are merged
        per_article_users = {}
        for u in users:
            raw_uname = u.get('username') or u.get('user') or u.get('name') or 'Unknown'
            uname = normalize_editor_name(raw_uname)

            entry = per_article_users.setdefault(uname, {
                'username': uname,
                'tokens_surviving': 0,
                'tokens_added_total': 0,
                'tokens_deleted': 0
            })
            entry['tokens_surviving'] += u.get('tokens_surviving', 0)
            entry['tokens_added_total'] += u.get('tokens_added_total', 0)
            entry['tokens_deleted'] += u.get('tokens_deleted', 0)

        # Compute total surviving tokens in article after normalization
        total_surviving_in_article = sum(v['tokens_surviving'] for v in per_article_users.values())

        # Now update global editor_data by normalized username
        for uname, info in per_article_users.items():
            if uname not in editor_data:
                editor_data[uname] = {
                    'username': uname,
                    'total_surviving_tokens': 0,
                    'total_edits': 0,
                    'total_minor_edits': 0,
                    'articles_contributed': 0,
                    'articles_appeared': set(),        # use set to avoid duplicates
                    'article_ranks': [],               # rank within article (will be filled below)
                    'article_shares': {},              # map title -> share
                    'article_contributions': {},       # map title -> tokens_surviving (for Gini)
                    'total_tokens_added': 0,
                    'total_tokens_deleted': 0,
                }

            ed = editor_data[uname]

            # Update surviving tokens & additions/deletions
            ed['total_surviving_tokens'] += info['tokens_surviving']
            ed['total_tokens_added'] += info.get('tokens_added_total', 0)
            ed['total_tokens_deleted'] += info.get('tokens_deleted', 0)

            # Edits / minor edits from revisions (using normalized names)
            ed['total_edits'] += per_article_edits.get(uname, 0)
            ed['total_minor_edits'] += per_article_minor_edits.get(uname, 0)

            # Article appearance tracking
            if title not in ed['articles_appeared']:
                ed['articles_appeared'].add(title)
                ed['articles_contributed'] += 1

            # Record per-article share and contribution
            share = (info['tokens_surviving'] / total_surviving_in_article) if total_surviving_in_article > 0 else 0.0
            ed['article_shares'][title] = round(share, 6)
            ed['article_contributions'][title] = max(0, info['tokens_surviving'])

        # Determine ranking within article by surviving tokens (descending)
        sorted_by_surviving = sorted(per_article_users.items(), key=lambda kv: kv[1]['tokens_surviving'], reverse=True)
        for i, (uname, info) in enumerate(sorted_by_surviving, start=1):
            # Ensure editor_data entry exists
            if uname not in editor_data:
                continue
            editor_data[uname]['article_ranks'].append(i)

    # Convert aggregated dict to list of rows with derived metrics
    editor_list = []
    for uname, data in editor_data.items():
        num_articles = data['articles_contributed'] or 0

        # Dominance score: times ranked <= 3
        dominance_score = sum(1 for r in data['article_ranks'] if r <= 3)

        # Max single-article share
        max_single_share = max(data['article_shares'].values()) if data['article_shares'] else 0.0

        # Gini on per-article contributions (tokens_surviving per article)
        contribution_values = list(data['article_contributions'].values()) if data['article_contributions'] else [0]
        gini = calculate_gini_coefficient(contribution_values)
        specialist_score = gini
        # generalist_score: scaled by number of articles (division by 10 normalises for broad portfolios)
        generalist_score = (1.0 - gini) * (num_articles / 10.0)

        # Survival rate
        survival_rate = (data['total_surviving_tokens'] / data['total_tokens_added']
                         if data['total_tokens_added'] > 0 else 0.0)

        # Edits per article
        edits_per_article = (data['total_edits'] / num_articles) if num_articles > 0 else 0.0

        tokens_per_edit = (data['total_surviving_tokens'] / data['total_edits']) if data['total_edits'] > 0 else 0.0

        # Fetch external user metadata (safe fallback if session/API not provided)
        user_meta = get_user_info(uname)

        editor_list.append({
            'username': uname,
            'total_surviving_tokens': data['total_surviving_tokens'],
            'total_edits': data['total_edits'],
            'total_minor_edits': data['total_minor_edits'],
            'articles_contributed': num_articles,
            'avg_rank_in_articles': round((sum(data['article_ranks']) / len(data['article_ranks'])) if data['article_ranks'] else 0.0, 2),
            'avg_share_in_articles': round((sum(data['article_shares'].values()) / len(data['article_shares'])) if data['article_shares'] else 0.0, 4),
            'total_tokens_added': data['total_tokens_added'],
            'total_tokens_deleted': data['total_tokens_deleted'],
            'survival_rate': round(survival_rate, 2),
            'edits_per_article': round(edits_per_article, 2),
            'tokens_per_edit': round(tokens_per_edit, 2),
            # new metrics
            'dominance_score': dominance_score,
            'max_single_share': round(max_single_share, 4),
            'specialist_score': round(specialist_score, 4),
            'generalist_score': round(generalist_score, 4),
            # metadata
            'gender': user_meta.get('gender', 'unknown'),
            'highest_rank': user_meta.get('highest_rank', 'user'),
            'is_schiedsrichter': user_meta.get('is_schiedsrichter', False),
            'is_checkuser': user_meta.get('is_checkuser', False),
            'is_bot': user_meta.get('is_bot', False),
            'global_edits': user_meta.get('global_edits', 0),
            # convenience fields for later inspection
            'n_article_shares': len(data['article_shares']),
        })

    # Sort by total surviving tokens and assign rank
    editor_list.sort(key=lambda e: e['total_surviving_tokens'], reverse=True)
    for i, ed in enumerate(editor_list, start=1):
        ed['rank'] = i

    df = pd.DataFrame(editor_list)

    # Preferred column order
    cols = [
        'rank', 'username', 'total_surviving_tokens', 'total_edits', 'total_minor_edits',
        'articles_contributed', 'avg_rank_in_articles', 'avg_share_in_articles',
        'dominance_score', 'max_single_share', 'specialist_score', 'generalist_score',
        'total_tokens_added', 'total_tokens_deleted', 'survival_rate',
        'edits_per_article', 'tokens_per_edit',
        'gender', 'highest_rank', 'is_schiedsrichter', 'is_checkuser', 'is_bot', 'global_edits'
    ]
    # Some columns may not exist if no editors; guard accordingly
    cols_present = [c for c in cols if c in df.columns]
    df = df[cols_present]

    return df

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    print("="*70)
    print("WIKIPEDIA FORENSIC ANALYSIS PIPELINE")
    print("="*70)
    print(f"Topic: {TOPIC.upper()}")
    print(f"Output directory: {OUTDIR}")
    print(f"Wikipedia project: {PROJECT}")
    print(f"Time window: {START_TIMESTAMP} → {END_TIMESTAMP}")
    print(f"Categories loaded from: {CATEGORIES_FILE}")
    print(f"Categories ({len(CATEGORIES)}): {', '.join(CATEGORIES[:3])}")
    if len(CATEGORIES) > 3:
        print(f"  ... and {len(CATEGORIES) - 3} more")
    if FORCED_ARTICLES:
        print(f"Forced articles ({len(FORCED_ARTICLES)}): {', '.join(FORCED_ARTICLES[:3])}")
        if len(FORCED_ARTICLES) > 3:
            print(f"  ... and {len(FORCED_ARTICLES) - 3} more")
    print(f"Top N articles: {TOP_N_ARTICLES}")
    print("="*70)

    
    # Step 1: Collect articles from categories + forced articles
    articles = collect_articles(CATEGORIES, forced_articles=FORCED_ARTICLES)
    
    
    # Step 2: Rank by pageviews
    ranked_df = rank_by_pageviews(
        articles, 
        PAGEVIEWS_START, 
        PAGEVIEWS_END, 
        top_n=TOP_N_ARTICLES
    )
    
    print(f"\nTop 10 articles by pageviews:")
    for idx, row in ranked_df.head(10).iterrows():
        print(f"  {row['rank']:3d}. {row['title']} ({row['pageviews']:,} views)")
    
    # Step 3: Analyze each article
    print(f"\n{'='*70}")
    print(f"ANALYZING TOP {TOP_N_ARTICLES} ARTICLES")
    print(f"{'='*70}\n")
    
    results = []
    failed = []
    
    for idx, row in ranked_df.iterrows():
        title = row['title']
        rank = row['rank']
        pageviews = row['pageviews']
        
        print(f"\n[{rank}/{TOP_N_ARTICLES}] {title} ({pageviews:,} views)")
        
        try:
            result = analyze_article(title, START_TIMESTAMP, END_TIMESTAMP)
            if result:
                result['rank'] = rank
                result['pageviews'] = pageviews
                results.append(result)
            else:
                failed.append(title)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            failed.append(title)
        
        # Small delay between articles
        time.sleep(0.5)
    
    # Step 4: Save results
    print(f"\n{'='*70}")
    print("SAVING RESULTS")
    print(f"{'='*70}")
    
    if results:
        results_df = pd.DataFrame(results)
        
        # Reorder columns for better readability
        column_order = [
            'rank', 'title', 'pageviews', 'total_edits', 'minor_edits',
            'creator', 'creation_date', 'edits_per_editor',
            'top1_edit_share', 'top3_edit_share', 'top5_edit_share', 'top10_edit_share',
            'top1_surviving_share', 'top3_surviving_share', 'top5_surviving_share', 'top10_surviving_share',
            'survived_text', 'top_contributors', 'n_total', 'n_changed'
        ]
        
        results_df = results_df[column_order]
        results_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")
        
        print(f"✓ Saved results for {len(results)} articles to {RESULTS_CSV}")
        
        # Print summary statistics
        print(f"\nSummary Statistics:")
        print(f"  Successfully analyzed: {len(results)}")
        print(f"  Failed: {len(failed)}")
        if failed:
            print(f"  Failed articles: {', '.join(failed[:5])}")
            if len(failed) > 5:
                print(f"    ... and {len(failed) - 5} more")
        
        print(f"\n  Average edits per article: {results_df['total_edits'].mean():.1f}")
        print(f"  Average Top1 surviving share: {results_df['top1_surviving_share'].mean():.2f}")
        survived_text_mean = results_df['survived_text'].dropna().mean()
        print(f"  Average survived baseline text: {survived_text_mean:.2f}")
        
        # Step 5: Aggregate editor statistics
        print(f"\n{'='*70}")
        print("AGGREGATING EDITOR STATISTICS")
        print(f"{'='*70}")
        
        editor_df = aggregate_editor_statistics(ranked_df, START_TIMESTAMP, END_TIMESTAMP)
        
        # Save top 100 editors
        top_editors = editor_df.head(100)
        top_editors.to_csv(EDITOR_RANKINGS_CSV, index=False, encoding="utf-8-sig")
        
        print(f"\n✓ Saved top 100 editor rankings to {EDITOR_RANKINGS_CSV}")
        print(f"\nTop 10 Editors by Surviving Tokens:")
        for idx, row in top_editors.head(10).iterrows():
            print(f"  {row['rank']:3d}. {row['username']}: {row['total_surviving_tokens']:,} tokens "
                  f"({row['total_edits']} edits, {row['articles_contributed']} articles)")
        
    else:
        print("ERROR: No results to save!")
    
    print(f"\n{'='*70}")
    print("PIPELINE COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()