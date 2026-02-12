#!/usr/bin/env python3
"""
Enrich analysis_results.csv and top100_editor_rankings.csv with edit war metrics
from the articles folder (deletion_log.json, user_statistics.json, token_attribution.json)
"""

import json
import os
import sys
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

# Parse command line argument
if len(sys.argv) < 2:
    print("Usage: python enrich_editwar.py [israel|ukraine|deutsche_politik]")
    sys.exit(1)

TOPIC = sys.argv[1].lower()

if TOPIC not in ["israel", "ukraine", "deutsche_politik"]:
    print(f"Error: Invalid topic '{TOPIC}'. Must be one of: israel, ukraine, deutsche_politik")
    sys.exit(1)

# Set paths based on topic
DATA_DIR = Path(f"data_{TOPIC}")
ARTICLES_DIR = Path(f"{DATA_DIR}/articles")

ANALYSIS_CSV = DATA_DIR / "analysis_results.csv"
EDITOR_RANKINGS_CSV = DATA_DIR / "top100_editor_rankings.csv"

# Output paths
ANALYSIS_OUTPUT = DATA_DIR / "analysis_results_with_editwar.csv"
EDITOR_OUTPUT = DATA_DIR / "top100_editor_rankings_with_editwar.csv"

print("="*80)
print("ENRICHING CSV FILES WITH EDIT WAR METRICS")
print("="*80)
print(f"Topic: {TOPIC.upper()}")
print(f"Data directory: {DATA_DIR}")
print(f"Articles directory: {ARTICLES_DIR}")
print("="*80 + "\n")


def analyze_article_edit_war(article_folder):
    """
    Analyze edit war metrics for a single article.
    Returns dict with conflict_index, combatants_count_e, raw_m_sum, gatekeeper.
    """
    # Check if required files exist
    stats_path = os.path.join(article_folder, "user_statistics.json")
    del_log_path = os.path.join(article_folder, "deletion_log.json")
    
    if not os.path.exists(stats_path) or not os.path.exists(del_log_path):
        return None
    
    try:
        # Load files
        with open(stats_path, 'r', encoding='utf-8') as f:
            stats = json.load(f)
        with open(del_log_path, 'r', encoding='utf-8') as f:
            del_log = json.load(f)
    except Exception as e:
        print(f"  Error loading files for {article_folder}: {e}")
        return None
    
    # 1. Seniority Map
    seniority = {u['username']: u['tokens_added_total'] for u in stats['users']}
    seniority["__BASELINE__"] = 0
    
    # 2. Group deletions by revision and pair (event-based)
    events = defaultdict(set)
    for entry in del_log['deletions']:
        pair = (entry['deleted_by'], entry['original_author'])
        events[entry['revision_id']].add(pair)
    
    # 3. Who deleted whom? (for mutuality check)
    who_deleted_whom = defaultdict(set)
    
    # Calculate M-Score on event basis
    m_raw = 0
    for rev_id, pairs in events.items():
        for deleter, author in pairs:
            if deleter in seniority and author in seniority and author != "__BASELINE__":
                who_deleted_whom[deleter].add(author)
                # Paper logic: min(Ni, Nj)
                m_raw += min(seniority[deleter], seniority[author])
    
    # 4. Army size E (only users in mutual conflicts)
    combatants = set()
    for user_a, deleted_list in who_deleted_whom.items():
        for user_b in deleted_list:
            if user_b in who_deleted_whom and user_a in who_deleted_whom[user_b]:
                combatants.add(user_a)
                combatants.add(user_b)
    
    E = len(combatants)
    
    # 5. Normalization (index scaling)
    final_score = (E * m_raw) / 100000
    
    # 6. Gatekeeper (user with highest share of current content)
    gatekeeper = "N/A"
    if stats['users']:
        gatekeeper = max(stats['users'], key=lambda x: x.get('share_of_current', 0))['username']
    
    return {
        "conflict_index": round(final_score, 2),
        "combatants_count_e": E,
        "raw_m_sum": m_raw,
        "gatekeeper": gatekeeper
    }


def get_editor_deletions(article_folder, editor_name):
    """
    Get deletion statistics for a specific editor in an article.
    Returns: {tokens_deleted_by_editor, tokens_deleted_of_editor, mutual_conflicts}
    """
    del_log_path = os.path.join(article_folder, "deletion_log.json")
    
    if not os.path.exists(del_log_path):
        return None
    
    try:
        with open(del_log_path, 'r', encoding='utf-8') as f:
            del_log = json.load(f)
    except Exception:
        return None
    
    tokens_deleted_by = 0
    tokens_deleted_of = 0
    who_editor_deleted = set()
    who_deleted_editor = set()
    
    for entry in del_log['deletions']:
        deleter = entry['deleted_by']
        author = entry['original_author']
        # Count each deletion as 1 token (no 'tokens_deleted' field in your data)
        
        if deleter == editor_name and author != "__BASELINE__":
            tokens_deleted_by += 1
            who_editor_deleted.add(author)
        
        if author == editor_name and deleter != "__BASELINE__":
            tokens_deleted_of += 1
            who_deleted_editor.add(deleter)
    
    # Mutual conflicts: users who deleted editor AND were deleted by editor
    mutual_conflicts = who_editor_deleted & who_deleted_editor
    
    return {
        'tokens_deleted_by_editor': tokens_deleted_by,
        'tokens_deleted_of_editor': tokens_deleted_of,
        'mutual_conflicts_count': len(mutual_conflicts)
    }


def enrich_analysis_results():
    """
    Enrich analysis_results.csv with edit war metrics at article level.
    """
    print("Loading analysis results...")
    
    if not os.path.exists(ANALYSIS_CSV):
        print(f"Error: {ANALYSIS_CSV} not found")
        return
    
    df = pd.read_csv(ANALYSIS_CSV, encoding='utf-8-sig')
    print(f"✓ Loaded {len(df)} articles")
    
    # Add new columns
    df['Conflict_Index'] = 0.0
    df['Combatants_Count'] = 0
    df['Raw_M_Sum'] = 0
    df['Gatekeeper'] = "N/A"
    
    print("\nAnalyzing edit war metrics for articles...")
    
    articles_processed = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Articles"):
        title = row.get('title') or row.get('Title')
        if not title:
            continue
        
        # Replace spaces with underscores for folder name
        title_folder = title.replace(' ', '_')
        article_folder = os.path.join(ARTICLES_DIR, title_folder)
        
        if not os.path.exists(article_folder):
            # Try without underscore replacement as fallback
            article_folder = os.path.join(ARTICLES_DIR, title)
            if not os.path.exists(article_folder):
                continue
        
        metrics = analyze_article_edit_war(article_folder)
        
        if metrics:
            df.at[idx, 'Conflict_Index'] = metrics['conflict_index']
            df.at[idx, 'Combatants_Count'] = metrics['combatants_count_e']
            df.at[idx, 'Raw_M_Sum'] = metrics['raw_m_sum']
            df.at[idx, 'Gatekeeper'] = metrics['gatekeeper']
            articles_processed += 1
    
    # Save enriched data
    df.to_csv(ANALYSIS_OUTPUT, index=False, encoding='utf-8-sig')
    
    print(f"\n✅ Enriched analysis results saved to: {ANALYSIS_OUTPUT}")
    print(f"   Articles processed: {articles_processed}/{len(df)}")
    
    # Summary statistics
    print(f"\nConflict Index Statistics:")
    print(f"  Mean: {df['Conflict_Index'].mean():.2f}")
    print(f"  Median: {df['Conflict_Index'].median():.2f}")
    print(f"  Max: {df['Conflict_Index'].max():.2f}")
    print(f"  Min: {df['Conflict_Index'].min():.2f}")
    
    print(f"\nTop 5 Most Contested Articles:")
    top_conflicts = df.nlargest(5, 'Conflict_Index')[['title', 'Conflict_Index', 'Combatants_Count', 'Gatekeeper']]
    print(top_conflicts.to_string(index=False))


def enrich_editor_rankings():
    """
    Enrich editor rankings with aggregated edit war metrics across all articles.
    """
    print("\n" + "="*80)
    print("ENRICHING EDITOR RANKINGS")
    print("="*80 + "\n")
    print("Loading editor rankings...")
    
    if not os.path.exists(EDITOR_RANKINGS_CSV):
        print(f"Error: {EDITOR_RANKINGS_CSV} not found")
        return
    
    df = pd.read_csv(EDITOR_RANKINGS_CSV, encoding='utf-8-sig')
    print(f"✓ Loaded {len(df)} editors")
    
    # Detect the column name (could be 'Editor' or 'username')
    editor_col = 'username' if 'username' in df.columns else 'Editor'
    
    # Add new columns
    df['Total_Tokens_Deleted_By_Editor'] = 0
    df['Total_Tokens_Deleted_Of_Editor'] = 0
    df['Total_Mutual_Conflicts'] = 0
    df['Articles_With_Deletions'] = 0
    
    print("\nAnalyzing deletion patterns for editors across all articles...")
    
    # Get all article folders
    article_folders = [os.path.join(ARTICLES_DIR, d) for d in os.listdir(ARTICLES_DIR) 
                      if os.path.isdir(os.path.join(ARTICLES_DIR, d))]
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Editors"):
        editor = row[editor_col]
        
        total_deleted_by = 0
        total_deleted_of = 0
        total_mutual = 0
        articles_with_deletions = 0
        
        # Aggregate across all articles
        for article_folder in article_folders:
            deletion_stats = get_editor_deletions(article_folder, editor)
            
            if deletion_stats:
                total_deleted_by += deletion_stats['tokens_deleted_by_editor']
                total_deleted_of += deletion_stats['tokens_deleted_of_editor']
                total_mutual += deletion_stats['mutual_conflicts_count']
                
                if deletion_stats['tokens_deleted_by_editor'] > 0 or deletion_stats['tokens_deleted_of_editor'] > 0:
                    articles_with_deletions += 1
        
        df.at[idx, 'Total_Tokens_Deleted_By_Editor'] = total_deleted_by
        df.at[idx, 'Total_Tokens_Deleted_Of_Editor'] = total_deleted_of
        df.at[idx, 'Total_Mutual_Conflicts'] = total_mutual
        df.at[idx, 'Articles_With_Deletions'] = articles_with_deletions
    
    # Calculate deletion ratio
    df['Deletion_Ratio'] = df.apply(
        lambda row: round(row['Total_Tokens_Deleted_By_Editor'] / row['Total_Tokens_Deleted_Of_Editor'], 2)
        if row['Total_Tokens_Deleted_Of_Editor'] > 0 else 0.0,
        axis=1
    )
    
    # Save enriched data
    df.to_csv(EDITOR_OUTPUT, index=False, encoding='utf-8-sig')
    
    print(f"\n✅ Enriched editor rankings saved to: {EDITOR_OUTPUT}")
    
    # Summary statistics
    print(f"\nDeletion Statistics:")
    print(f"  Total tokens deleted by editors: {df['Total_Tokens_Deleted_By_Editor'].sum():,}")
    print(f"  Total tokens deleted of editors: {df['Total_Tokens_Deleted_Of_Editor'].sum():,}")
    print(f"  Average mutual conflicts per editor: {df['Total_Mutual_Conflicts'].mean():.1f}")
    
    print(f"\nTop 5 Most Aggressive Deleters:")
    top_deleters = df.nlargest(5, 'Total_Tokens_Deleted_By_Editor')[
        ['rank', editor_col, 'Total_Tokens_Deleted_By_Editor', 'Total_Tokens_Deleted_Of_Editor', 'Deletion_Ratio']
    ]
    print(top_deleters.to_string(index=False))
    
    print(f"\nTop 5 Most Deleted Editors:")
    most_deleted = df.nlargest(5, 'Total_Tokens_Deleted_Of_Editor')[
        ['rank', editor_col, 'Total_Tokens_Deleted_Of_Editor', 'Total_Tokens_Deleted_By_Editor', 'Deletion_Ratio']
    ]
    print(most_deleted.to_string(index=False))


def main():
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        print(f"Error: {DATA_DIR} directory not found")
        print(f"Run the pipeline first: python wikipedia_pipeline.py {TOPIC}")
        return
    
    # Check if articles directory exists
    if not os.path.exists(ARTICLES_DIR):
        print(f"Error: {ARTICLES_DIR} directory not found")
        return
    
    # Count available articles
    article_folders = [d for d in os.listdir(ARTICLES_DIR) 
                      if os.path.isdir(os.path.join(ARTICLES_DIR, d))]
    print(f"Found {len(article_folders)} article folders in {ARTICLES_DIR}\n")
    
    # Enrich both CSV files
    enrich_analysis_results()
    enrich_editor_rankings()
    
    print("\n" + "="*80)
    print("ENRICHMENT COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()