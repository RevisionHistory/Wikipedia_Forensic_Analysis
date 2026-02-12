#!/usr/bin/env python3
"""
wiki_surviving_share.py

Usage:
  python wiki_surviving_share.py "Article title" "2025-01-01T00:00:00Z" "2025-12-31T23:59:59Z"
  
  # Resume from previous checkpoint:
  python wiki_surviving_share.py "Article title" "2025-01-01T00:00:00Z" "2025-12-31T23:59:59Z" --resume

Output: 
  - JSON metrics to stdout
  - Comprehensive state saved to articles/<sanitized_title>/
"""

from __future__ import annotations
import sys
import time
import json
import re
import unicodedata
import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
from array import array
from difflib import SequenceMatcher
from collections import Counter
import requests

# === CONFIGURE HERE ===
USER_AGENT = "WikipediaForensic/0.1 (research; https://your.domain/; your-email@example.com) Python/requests"
FROM_EMAIL = "your-email@example.com"

# Default endpoint (can be overridden by pipeline)
WIKI_API_ENDPOINT = "https://de.wikipedia.org/w/api.php"
OUTPUT_DIR = Path("articles")  # Default, will be overridden by pipeline

# These will be set by the pipeline when called programmatically
_CURRENT_TOPIC = None
_TOPIC_CONFIG = None

def set_topic_config(topic: str, config: dict):
    """Called by pipeline to configure for specific topic"""
    global _CURRENT_TOPIC, _TOPIC_CONFIG, WIKI_API_ENDPOINT, OUTPUT_DIR
    _CURRENT_TOPIC = topic
    _TOPIC_CONFIG = config
    WIKI_API_ENDPOINT = config.get('api_endpoint', WIKI_API_ENDPOINT)
    OUTPUT_DIR = Path(config.get('output_dir', OUTPUT_DIR))  
    print(f"[CONFIG] Set OUTPUT_DIR to: {OUTPUT_DIR}")
# ======================

try:
    import mwparserfromhell
    def wikitext_to_text(wikitext: str) -> str:
        try:
            parsed = mwparserfromhell.parse(wikitext or "")
            return parsed.strip_code(normalize=True, collapse=True)
        except Exception:
            return strip_wikitext_simple(wikitext)
except Exception:
    def wikitext_to_text(wikitext: str) -> str:
        return strip_wikitext_simple(wikitext)

def strip_wikitext_simple(wikitext: str) -> str:
    s = wikitext or ""
    s = re.sub(r"\{\{[^}]*\}\}", " ", s)
    s = re.sub(r"\[\[File:[^\]]*\]\]", " ", s)
    s = re.sub(r"\[\[([^|\]]*\|)?([^\]]+)\]\]", r"\2", s)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

# -------------------------
# Provenance/token code
# -------------------------
BASELINE_USER = 0

def tokenize(text: str) -> List[str]:
    text = unicodedata.normalize("NFC", text or "")
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

class ArticleProvenance:
    def __init__(self, baseline_text: str):
        self.token_pool: Dict[str,int] = {}
        self.strings: List[str] = [None]
        self.next_token_id = 1
        self.user_map: Dict[str,int] = {}
        self.user_revmap: Dict[int,str] = {}
        self.next_user_id = 1
        self.tokens: array = array('I')
        self.last_touches: array = array('I')
        self.deletion_log: List[Any] = []
        self.revision_history: List[Dict[str,Any]] = []
        self._add_user("__BASELINE__", user_id=BASELINE_USER)
        for t in tokenize(baseline_text):
            tid = self._intern_token(t)
            self.tokens.append(tid)
            self.last_touches.append(BASELINE_USER)

    def _intern_token(self, s: str) -> int:
        if s in self.token_pool:
            return self.token_pool[s]
        tid = self.next_token_id
        self.token_pool[s] = tid
        self.strings.append(s)
        self.next_token_id += 1
        return tid

    def _add_user(self, username: str, user_id: int = None) -> int:
        if username in self.user_map:
            return self.user_map[username]
        if user_id is None:
            uid = self.next_user_id
            self.next_user_id += 1
        else:
            uid = user_id
            if uid >= self.next_user_id:
                self.next_user_id = uid + 1
        self.user_map[username] = uid
        self.user_revmap[uid] = username
        return uid

    def get_user_id(self, username: str) -> int:
        if username == "__BASELINE__":
            return BASELINE_USER
        return self.user_map.get(username) or self._add_user(username)

    def apply_revision(self, rev: Dict[str, Any]):
        username = rev.get('user') or "Unknown"
        user_id = self.get_user_id(username)
        new_tokens_str = tokenize(rev.get('text') or "")
        new_tokens_ids = [self._intern_token(s) for s in new_tokens_str]

        sm = SequenceMatcher(a=list(self.tokens), b=new_tokens_ids, autojunk=False)
        new_tokens_out = array('I')
        new_last_touches_out = array('I')

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                new_tokens_out.extend(self.tokens[i1:i2])
                new_last_touches_out.extend(self.last_touches[i1:i2])
            elif tag == "delete":
                for k in range(i1, i2):
                    self.deletion_log.append((rev.get('rev_id'), user_id, self.tokens[k], self.last_touches[k]))
            elif tag == "insert":
                for tid in new_tokens_ids[j1:j2]:
                    new_tokens_out.append(tid)
                    new_last_touches_out.append(user_id)
            elif tag == "replace":
                for k in range(i1, i2):
                    self.deletion_log.append((rev.get('rev_id'), user_id, self.tokens[k], self.last_touches[k]))
                for tid in new_tokens_ids[j1:j2]:
                    new_tokens_out.append(tid)
                    new_last_touches_out.append(user_id)
            else:
                raise RuntimeError("Unknown opcode: " + tag)

        self.tokens = new_tokens_out
        self.last_touches = new_last_touches_out
        
        # Track revision metadata
        self.revision_history.append({
            "rev_id": rev.get('rev_id'),
            "user": username,
            "user_id": user_id,
            "timestamp": rev.get('timestamp'),
            "tokens_count": len(self.tokens)
        })

    def compute_surviving_shares(self):
        N_total = len(self.tokens)
        counts = Counter()
        N_baseline = 0
        for uid in self.last_touches:
            if uid == BASELINE_USER:
                N_baseline += 1
            else:
                counts[uid] += 1
        return N_total, N_baseline, dict(counts)

    def reconstruct_text(self) -> str:
        out = [ self.strings[tid] for tid in self.tokens ]
        if not out:
            return ""
        parts = [out[0]]
        for tok in out[1:]:
            if re.match(r'^[^\w\s]$', tok, flags=re.UNICODE):
                parts.append(tok)
            else:
                parts.append(' ' + tok)
        return ''.join(parts)
    
    def save_checkpoint(self, filepath: Path):
        """Save complete state for resumption"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'token_pool': self.token_pool,
                'strings': self.strings,
                'next_token_id': self.next_token_id,
                'user_map': self.user_map,
                'user_revmap': self.user_revmap,
                'next_user_id': self.next_user_id,
                'tokens': list(self.tokens),
                'last_touches': list(self.last_touches),
                'deletion_log': self.deletion_log,
                'revision_history': self.revision_history
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    @classmethod
    def load_checkpoint(cls, filepath: Path) -> 'ArticleProvenance':
        """Load state from checkpoint"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        # Create empty instance and restore state
        instance = cls.__new__(cls)
        instance.token_pool = data['token_pool']
        instance.strings = data['strings']
        instance.next_token_id = data['next_token_id']
        instance.user_map = data['user_map']
        instance.user_revmap = data['user_revmap']
        instance.next_user_id = data['next_user_id']
        instance.tokens = array('I', data['tokens'])
        instance.last_touches = array('I', data['last_touches'])
        instance.deletion_log = data['deletion_log']
        instance.revision_history = data['revision_history']
        return instance

# -------------------------
# Output generation
# -------------------------
def generate_comprehensive_output(art: ArticleProvenance, output_dir: Path, 
                                  title: str, start_ts: str, end_ts: str, 
                                  metrics: Dict[str, Any]):
    """Generate all output files"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[INFO] Generating comprehensive output in {output_dir}")
    
    # 1. Annotated text (HTML visualization)
    html_path = output_dir / "annotated_text.html"
    generate_annotated_html(art, html_path, title)
    
    # 2. Token-level attribution (JSON)
    token_path = output_dir / "token_attribution.json"
    generate_token_attribution(art, token_path)
    
    # 3. Deletion log (JSON)
    deletion_path = output_dir / "deletion_log.json"
    generate_deletion_log(art, deletion_path)
    
    # 4. User statistics (JSON)
    user_stats_path = output_dir / "user_statistics.json"
    generate_user_statistics(art, user_stats_path)
    
    # 5. Summary metrics (JSON)
    summary_path = output_dir / "summary_metrics.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    # 6. Save checkpoint for resumption
    checkpoint_path = output_dir / "checkpoint.pkl"
    art.save_checkpoint(checkpoint_path)
    
    # 7. Plain text output
    text_path = output_dir / "final_text.txt"
    with open(text_path, 'w', encoding='utf-8') as f:
        f.write(art.reconstruct_text())
    
    print(f"[INFO] ✓ Generated 7 output files:")
    print(f"       - annotated_text.html (visual attribution)")
    print(f"       - token_attribution.json (machine-readable)")
    print(f"       - deletion_log.json (all deletions)")
    print(f"       - user_statistics.json (contributor stats)")
    print(f"       - summary_metrics.json (top-level metrics)")
    print(f"       - checkpoint.pkl (resumable state)")
    print(f"       - final_text.txt (plain text)")

def generate_annotated_html(art: ArticleProvenance, filepath: Path, title: str):
    """Generate HTML with color-coded authorship"""
    # Assign colors to top contributors
    N_total, N_baseline, counts_by_uid = art.compute_surviving_shares()
    top_users = sorted(counts_by_uid.items(), key=lambda x: x[1], reverse=True)[:10]
    
    colors = [
        '#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8',
        '#F7DC6F', '#BB8FCE', '#85C1E2', '#F8B88B', '#ABEBC6'
    ]
    
    user_colors = {BASELINE_USER: '#E8E8E8'}  # Gray for baseline
    for i, (uid, _) in enumerate(top_users):
        user_colors[uid] = colors[i % len(colors)]
    
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{title} - Token Attribution</title>
    <style>
        body {{ font-family: Georgia, serif; line-height: 1.6; margin: 40px; max-width: 900px; }}
        h1 {{ color: #333; }}
        .legend {{ background: #f5f5f5; padding: 15px; margin: 20px 0; border-radius: 5px; }}
        .legend-item {{ display: inline-block; margin-right: 20px; margin-bottom: 5px; }}
        .color-box {{ display: inline-block; width: 20px; height: 20px; margin-right: 5px; 
                     vertical-align: middle; border: 1px solid #ccc; }}
        .token {{ padding: 2px 1px; cursor: help; }}
        .content {{ font-size: 16px; }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="legend">
        <strong>Top Contributors:</strong><br>
"""
    
    for uid, count in top_users[:10]:
        username = art.user_revmap[uid]
        color = user_colors[uid]
        pct = 100 * count / (N_total - N_baseline) if (N_total - N_baseline) > 0 else 0
        html += f'        <div class="legend-item"><span class="color-box" style="background-color: {color};"></span> {username} ({pct:.1f}%)</div>\n'
    
    html += '        <div class="legend-item"><span class="color-box" style="background-color: #E8E8E8;"></span> Baseline</div>\n'
    html += '    </div>\n    <div class="content">\n'
    
    # Generate annotated tokens
    for i, tid in enumerate(art.tokens):
        token_str = art.strings[tid]
        uid = art.last_touches[i]
        username = art.user_revmap.get(uid, "Unknown")
        color = user_colors.get(uid, '#CCCCCC')
        
        # Escape HTML
        token_html = token_str.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        html += f'<span class="token" style="background-color: {color};" title="{username}">{token_html}</span>'
    
    html += """
    </div>
</body>
</html>"""
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html)

def generate_token_attribution(art: ArticleProvenance, filepath: Path):
    """Generate JSON with token-level attribution"""
    tokens_data = []
    for i, tid in enumerate(art.tokens):
        tokens_data.append({
            "position": i,
            "token": art.strings[tid],
            "author_id": int(art.last_touches[i]),
            "author": art.user_revmap.get(art.last_touches[i], "Unknown")
        })
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump({
            "total_tokens": len(tokens_data),
            "tokens": tokens_data
        }, f, indent=2, ensure_ascii=False)

def generate_deletion_log(art: ArticleProvenance, filepath: Path):
    """Generate JSON with all deletions"""
    deletions = []
    for rev_id, deleter_uid, token_id, original_author_uid in art.deletion_log:
        deletions.append({
            "revision_id": rev_id,
            "deleted_by": art.user_revmap.get(deleter_uid, "Unknown"),
            "deleted_by_id": deleter_uid,
            "token": art.strings[token_id],
            "original_author": art.user_revmap.get(original_author_uid, "Unknown"),
            "original_author_id": original_author_uid
        })
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump({
            "total_deletions": len(deletions),
            "deletions": deletions
        }, f, indent=2, ensure_ascii=False)

def generate_user_statistics(art: ArticleProvenance, filepath: Path):
    """Generate detailed user statistics"""
    N_total, N_baseline, counts_by_uid = art.compute_surviving_shares()
    N_changed = N_total - N_baseline
    
    # Count deletions by user
    deletions_by = Counter()
    deletions_of = Counter()
    for _, deleter_uid, _, original_uid in art.deletion_log:
        deletions_by[deleter_uid] += 1
        deletions_of[original_uid] += 1
    
    # Compile user stats
    users = []
    for uid, username in art.user_revmap.items():
        if uid == BASELINE_USER:
            continue
        surviving = counts_by_uid.get(uid, 0)
        deleted = deletions_of.get(uid, 0)
        total_added = surviving + deleted
        
        users.append({
            "username": username,
            "user_id": uid,
            "tokens_surviving": surviving,
            "tokens_deleted": deleted,
            "tokens_added_total": total_added,
            "survival_rate": surviving / total_added if total_added > 0 else 0,
            "share_of_current": surviving / N_changed if N_changed > 0 else 0,
            "deletions_made": deletions_by.get(uid, 0)
        })
    
    users.sort(key=lambda u: u["tokens_surviving"], reverse=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump({
            "total_contributors": len(users),
            "total_tokens": N_total,
            "baseline_tokens": N_baseline,
            "changed_tokens": N_changed,
            "users": users
        }, f, indent=2, ensure_ascii=False)

# -------------------------
# Wikimedia API helpers
# -------------------------
def fetch_revisions(title: str, start_ts: str, end_ts: str, 
                   endpoint: str = WIKI_API_ENDPOINT,
                   after_rev_id: Optional[int] = None) -> List[Dict[str,Any]]:
    """Fetch revisions with optional continuation from checkpoint"""
    print(f"\n[INFO] Fetching revisions for: '{title}'")
    print(f"[INFO] Timeframe: {start_ts} → {end_ts}")
    if after_rev_id:
        print(f"[INFO] Resuming after revision ID: {after_rev_id}")
    t0 = time.time()

    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "From": FROM_EMAIL
    })

    revisions: List[Dict[str,Any]] = []
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "titles": title,
        "rvprop": "ids|timestamp|user|content",
        "rvlimit": "max",
        "rvstart": start_ts,
        "rvend": end_ts,
        "rvdir": "newer",
        "formatversion": "2",
        "rvslots": "main"
    }

    cont = {}
    request_count = 0
    skip_mode = after_rev_id is not None

    while True:
        q = dict(params)
        q.update(cont)
        request_count += 1

        resp = session.get(endpoint, params=q, timeout=60)
        if not resp.ok:
            print(f"[WARNING] Response status {resp.status_code}, retrying...")
            time.sleep(1)
            continue

        data = resp.json()
        pages = data.get("query", {}).get("pages", [])

        if pages:
            page = pages[0]
            batch = page.get("revisions", []) or []
            
            for r in batch:
                rev_id = r.get("revid")
                
                # If resuming, skip until we pass the checkpoint
                if skip_mode:
                    if rev_id == after_rev_id:
                        skip_mode = False
                        print(f"[INFO] Found checkpoint revision, resuming from next...")
                    continue
                
                revisions.append({
                    "rev_id": rev_id,
                    "user": r.get("user", "Unknown"),
                    "timestamp": r.get("timestamp"),
                    "text": r.get("slots", {}).get("main", {}).get("content", "")
                })

            if not skip_mode:
                print(f"[DEBUG] Retrieved batch of {len([r for r in batch if not skip_mode])} new revisions (total so far: {len(revisions)})")

        if "continue" in data:
            cont = data["continue"]
            time.sleep(0.1)
            continue

        break

    revisions.sort(key=lambda r: r["timestamp"])
    elapsed = time.time() - t0

    print(f"[INFO] Finished fetching revisions. Total: {len(revisions)} in {elapsed:.2f}s using {request_count} API calls.")

    return revisions

# -------------------------
# Orchestration & metrics
# -------------------------
def sanitize_filename(s: str) -> str:
    """Convert title to safe directory name"""
    s = re.sub(r'[^\w\s-]', '', s)
    s = re.sub(r'[-\s]+', '_', s)
    return s[:100]

def compute_metrics_for_wikipedia_article(title: str, start_ts: str, end_ts: str, 
                                         api_endpoint: str = WIKI_API_ENDPOINT,
                                         resume: bool = False,
                                         force_recompute: bool = False) -> Dict[str,Any]:
    print(f"\n[INFO] Starting analysis for article: {title}")
    t0 = time.time()
    
    # Setup output directory
    article_dir = OUTPUT_DIR / sanitize_filename(title)
    checkpoint_path = article_dir / "checkpoint.pkl"
    summary_path = article_dir / "summary_metrics.json"
    
    # Check if we can use existing results
    if not force_recompute and summary_path.exists() and checkpoint_path.exists():
        print(f"[INFO] Found existing analysis in {article_dir}")
        
        # Load and check if it matches our query
        with open(summary_path, 'r', encoding='utf-8') as f:
            existing_metrics = json.load(f)
        
        # Check if timeframe matches
        if (existing_metrics.get('Start') == start_ts and 
            existing_metrics.get('End') == end_ts and
            existing_metrics.get('Title') == title):
            print(f"[INFO] ✓ Exact match found! Using cached results.")
            print(f"[INFO] Original processing took {existing_metrics.get('processing_time_sec', 0):.2f}s")
            print(f"[INFO] To recompute, use --force flag")
            return existing_metrics
        elif existing_metrics.get('End') < end_ts:
            print(f"[INFO] Existing analysis ends at {existing_metrics.get('End')}")
            print(f"[INFO] Requested end: {end_ts}")
            print(f"[INFO] Will extend analysis (use --resume to confirm, or --force to start fresh)")
            if not resume:
                print(f"[WARNING] Add --resume flag to extend from checkpoint, or --force to recompute")
                return existing_metrics
        else:
            print(f"[INFO] Timeframe mismatch. Will recompute.")
    
    # Check for existing checkpoint
    art = None
    last_rev_id = None
    
    if resume and checkpoint_path.exists() and not force_recompute:
        print(f"[INFO] Loading checkpoint from {checkpoint_path}")
        art = ArticleProvenance.load_checkpoint(checkpoint_path)
        if art.revision_history:
            last_rev_id = art.revision_history[-1]['rev_id']
            print(f"[INFO] Checkpoint has {len(art.revision_history)} revisions, last: {last_rev_id}")
    
    # Fetch revisions (new or incremental)
    revisions = fetch_revisions(title, start_ts, end_ts, endpoint=api_endpoint, 
                                after_rev_id=last_rev_id)

    if not revisions and not art:
        print("[INFO] No revisions found in timeframe.")
        return {"Title": title, "error": "no revisions found in timeframe"}
    
    # Initialize or continue
    if not art:
        print(f"[INFO] Using first revision in window as baseline (rev_id={revisions[0]['rev_id']})")
        baseline_text = wikitext_to_text(revisions[0]["text"])
        art = ArticleProvenance(baseline_text)
        revisions = revisions[1:]  # Skip baseline
    
    # Apply new revisions
    if revisions:
        t_rev0 = time.time()
        total_revs = len(revisions)
        print(f"[INFO] Applying {total_revs} {'new ' if resume else ''}revisions...")

        for i, rev in enumerate(revisions, start=1):
            if i % 50 == 0 or i == total_revs:
                print(f"  [DEBUG] Processed {i}/{total_revs} revisions...")
            art.apply_revision({
                "rev_id": rev["rev_id"],
                "user": rev["user"],
                "text": wikitext_to_text(rev["text"]),
                "timestamp": rev["timestamp"]
            })

        t_rev = time.time() - t_rev0
        print(f"[INFO] Finished applying revisions in {t_rev:.2f}s "
              f"({total_revs/t_rev if t_rev>0 else 0:.2f} rev/s)")

    # Compute metrics
    N_total, N_baseline, counts_by_uid = art.compute_surviving_shares()
    N_changed = N_total - N_baseline

    user_counts = sorted(
        [(art.user_revmap[uid], cnt) for uid, cnt in counts_by_uid.items()],
        key=lambda x: x[1], reverse=True
    )

    def safe_div(n, d): return n/d if d else 0.0

    output = {
        "Title": title,
        "Start": start_ts,
        "End": end_ts,
        "Top1_Surviving_Share": safe_div(user_counts[0][1], N_changed) if user_counts else 0.0,
        "Top3_Surviving_Share": safe_div(sum(c for _, c in user_counts[:3]), N_changed),
        "Survived_Text": safe_div(N_baseline, N_total),
        "top_contributors": [u for u, _ in user_counts[:5]],
        "N_total": N_total,
        "N_changed": N_changed,
        "rev_count": len(art.revision_history),
        "processing_time_sec": time.time() - t0
    }

    print(f"[INFO] Analysis finished in {output['processing_time_sec']:.2f}s.")
    
    # Generate all outputs
    generate_comprehensive_output(art, article_dir, title, start_ts, end_ts, output)

    return output

# -------------------------
# CLI
# -------------------------
def main(argv):
    if len(argv) < 4:
        print("Usage: python wiki_surviving_share.py \"Article title\" \"2025-01-01T00:00:00Z\" \"2025-12-31T23:59:59Z\" [--resume]")
        sys.exit(1)
    
    title = argv[1]
    start_ts = argv[2]
    end_ts = argv[3]
    resume = "--resume" in argv
    
    out = compute_metrics_for_wikipedia_article(title, start_ts, end_ts, resume=resume)
    print("\n" + "="*60)
    print("SUMMARY METRICS:")
    print("="*60)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main(sys.argv)