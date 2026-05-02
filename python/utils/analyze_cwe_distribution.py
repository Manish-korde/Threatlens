"""
Analyze CWE Distribution
=========================
This script analyzes the actual CWE distribution in your NVD dataset
to help create a proper data-driven classification system.

Usage:
    python utils/analyze_cwe_distribution.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from collections import Counter
from data.loader import NVDJSONLoader
from config import Config


def analyze_cwe_distribution():
    """Analyze CWE distribution in the loaded dataset."""
    
    print("=" * 80)
    print("CWE Distribution Analysis")
    print("=" * 80)
    print("\nLoading NVD data...")
    
    # Load all data
    config = Config()
    loader = NVDJSONLoader(config)
    df = loader.load()
    
    print(f"\nTotal CVEs loaded: {len(df):,}")
    print(f"Date range: {df['published'].min()} to {df['published'].max()}")
    
    # Analyze CWE distribution
    print("\n" + "=" * 80)
    print("TOP 50 CWEs (Primary CWE)")
    print("=" * 80)
    
    cwe_counts = df['primary_cwe'].value_counts()
    total = len(df)
    
    print(f"\n{'Rank':<6} {'CWE ID':<20} {'Count':<10} {'Percentage':<12} {'Cumulative %'}")
    print("-" * 80)
    
    cumulative = 0
    for rank, (cwe, count) in enumerate(cwe_counts.head(50).items(), 1):
        pct = (count / total) * 100
        cumulative += pct
        print(f"{rank:<6} {cwe:<20} {count:<10,} {pct:>6.2f}%      {cumulative:>6.2f}%")
    
    # Analyze "Other" category
    print("\n" + "=" * 80)
    print("COVERAGE ANALYSIS")
    print("=" * 80)
    
    top_10_coverage = (cwe_counts.head(10).sum() / total) * 100
    top_20_coverage = (cwe_counts.head(20).sum() / total) * 100
    top_30_coverage = (cwe_counts.head(30).sum() / total) * 100
    top_50_coverage = (cwe_counts.head(50).sum() / total) * 100
    
    print(f"\nTop 10 CWEs cover: {top_10_coverage:.2f}% of dataset")
    print(f"Top 20 CWEs cover: {top_20_coverage:.2f}% of dataset")
    print(f"Top 30 CWEs cover: {top_30_coverage:.2f}% of dataset")
    print(f"Top 50 CWEs cover: {top_50_coverage:.2f}% of dataset")
    print(f"\nTotal unique CWEs: {df['primary_cwe'].nunique():,}")
    
    # Analyze current rule-based classification
    print("\n" + "=" * 80)
    print("CURRENT RULE-BASED CLASSIFICATION (for comparison)")
    print("=" * 80)
    
    from data.preprocessor import TextPreprocessor
    preprocessor = TextPreprocessor(config)
    
    # Apply rule-based classification
    df['rule_based_type'] = df['description'].apply(preprocessor.classify_vuln_type)
    
    print("\nVulnerability Type Distribution (Rule-Based):")
    print("-" * 80)
    rule_counts = df['rule_based_type'].value_counts()
    for vuln_type, count in rule_counts.items():
        pct = (count / total) * 100
        print(f"{vuln_type:<30} {count:>8,}  ({pct:>5.2f}%)")
    
    # Show "Other" class breakdown
    print("\n" + "=" * 80)
    print("WHAT'S IN THE 'OTHER' CLASS? (Top 20 CWEs)")
    print("=" * 80)
    
    other_mask = df['rule_based_type'] == 'Other'
    other_cwes = df[other_mask]['primary_cwe'].value_counts().head(20)
    
    print(f"\nTotal CVEs classified as 'Other': {other_mask.sum():,} ({(other_mask.sum()/total)*100:.2f}%)")
    print("\nTop CWEs in 'Other' class:")
    print("-" * 80)
    for cwe, count in other_cwes.items():
        pct = (count / other_mask.sum()) * 100
        print(f"{cwe:<20} {count:>8,}  ({pct:>5.2f}% of 'Other')")
    
    # Severity distribution
    print("\n" + "=" * 80)
    print("SEVERITY DISTRIBUTION")
    print("=" * 80)
    
    severity_counts = df['cvss_severity'].value_counts()
    print("\nCVSS Severity:")
    print("-" * 80)
    for severity, count in severity_counts.items():
        pct = (count / total) * 100
        print(f"{str(severity):<20} {count:>8,}  ({pct:>5.2f}%)")
    
    # Attack vector distribution
    print("\n" + "=" * 80)
    print("ATTACK VECTOR DISTRIBUTION")
    print("=" * 80)
    
    av_counts = df['attack_vector'].value_counts()
    print("\nAttack Vector:")
    print("-" * 80)
    for av, count in av_counts.items():
        pct = (count / total) * 100
        print(f"{str(av):<20} {count:>8,}  ({pct:>5.2f}%)")
    
    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    print(f"""
Based on this analysis:

1. TOP CWEs TO MAP:
   - Use top 20-30 CWEs as explicit classes
   - These cover {top_30_coverage:.1f}% of your dataset
   - Remaining {100-top_30_coverage:.1f}% can be "Other"

2. CURRENT ISSUES:
   - Rule-based "Other" class: {(rule_counts.get('Other', 0)/total)*100:.1f}%
   - This is TOO HIGH and loses information
   - Many specific CWEs are being lumped into "Other"

3. PROPOSED TASKS:
   Task 1: CWE Classification (top 20-30 CWEs + Other)
   Task 2: Severity (LOW/MEDIUM/HIGH/CRITICAL) ✓ Already good
   Task 3: Attack Vector (NETWORK/ADJACENT/LOCAL/PHYSICAL) ✓ Available in data

4. NEXT STEPS:
   - Create CWE mapping file (data/cwe_mappings.py)
   - Update preprocessor to use CWE instead of keywords
   - Retrain models with proper labels
""")
    
    print("=" * 80)
    print("Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    analyze_cwe_distribution()
