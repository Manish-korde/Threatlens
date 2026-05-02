"""
Migration Utility
=================
Helps transition from rule-based preprocessing to dynamic preprocessing.

Usage:
    python utils/migrate_to_dynamic.py [--compare] [--force]
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config import Config
from data.loader import NVDJSONLoader
from data.unified_preprocessor import UnifiedDynamicPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def compare_modes(config: Config):
    """Show what dynamic preprocessing provides."""
    logger.info("=" * 80)
    logger.info("DYNAMIC PREPROCESSING ANALYSIS")
    logger.info("=" * 80)

    # Load data
    loader = NVDJSONLoader(config)
    df = loader.load()
    logger.info(f"\nLoaded {len(df)} CVE records")

    # Build dynamic preprocessor
    logger.info("\n" + "=" * 80)
    logger.info("BUILDING DYNAMIC LABELS FROM DATASET")
    logger.info("=" * 80)
    
    config.dynamic_label.enabled = True
    dynamic_preprocessor = UnifiedDynamicPreprocessor(config)
    df_dynamic = dynamic_preprocessor.process_dataframe(df.copy())

    # Show statistics
    logger.info("\n" + "=" * 80)
    logger.info("RESULTS")
    logger.info("=" * 80)
    
    print(f"\nVulnerability Types: {df_dynamic['vuln_type'].nunique()} classes")
    print(f"CWE Classes: {df_dynamic['cwe_category'].nunique()} classes")
    print(f"Severity Levels: {df_dynamic['severity_label'].nunique()} classes")
    print(f"Vocabulary Size: {dynamic_preprocessor.vocab_size:,} tokens")

    # Show class distributions
    logger.info("\n" + "=" * 80)
    logger.info("VULNERABILITY TYPE DISTRIBUTION")
    logger.info("=" * 80)
    print("\n" + str(df_dynamic["vuln_type"].value_counts().head(10)))

    logger.info("\n" + "=" * 80)
    logger.info("CWE DISTRIBUTION (Top 10)")
    logger.info("=" * 80)
    print("\n" + str(df_dynamic["cwe_category"].value_counts().head(10)))

    logger.info("\n" + "=" * 80)
    logger.info("SEVERITY DISTRIBUTION")
    logger.info("=" * 80)
    print("\n" + str(df_dynamic["severity_label"].value_counts()))

    # Analyze "Other" class
    other_count = (df_dynamic["vuln_type"].str.contains("Other")).sum()
    other_pct = other_count / len(df_dynamic) * 100
    
    logger.info("\n" + "=" * 80)
    logger.info("'OTHER' CLASS ANALYSIS")
    logger.info("=" * 80)
    print(f"\n'Other' class: {other_count:,} samples ({other_pct:.1f}% of dataset)")
    print(f"Classified samples: {len(df_dynamic) - other_count:,} ({100-other_pct:.1f}%)")
    
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    print(f"\n✅ Data-driven classification with {100-other_pct:.1f}% coverage")
    print(f"✅ {df_dynamic['cwe_category'].nunique()} CWE classes (adaptive)")
    print(f"✅ {df_dynamic['vuln_type'].nunique()} vulnerability types (clustered)")
    print(f"✅ No hardcoded rules or keyword matching")


def migrate_to_dynamic(config: Config, force: bool = False):
    """Migrate to dynamic preprocessing and save the new preprocessor."""
    logger.info("=" * 80)
    logger.info("MIGRATING TO DYNAMIC PREPROCESSING")
    logger.info("=" * 80)

    # Check if old preprocessor exists
    old_path = os.path.join(config.data.processed_data_dir, "preprocessor.pkl")
    new_path = os.path.join(config.data.processed_data_dir, "unified_preprocessor.pkl")

    if os.path.exists(new_path) and not force:
        logger.error(f"\nDynamic preprocessor already exists at {new_path}")
        logger.error("Use --force to overwrite")
        return

    if os.path.exists(old_path):
        logger.info(f"\nFound legacy preprocessor at {old_path}")
        logger.info("Creating backup...")
        backup_path = old_path + ".legacy_backup"
        import shutil
        shutil.copy2(old_path, backup_path)
        logger.info(f"Backup saved to {backup_path}")

    # Load data and build dynamic preprocessor
    logger.info("\nLoading NVD data...")
    loader = NVDJSONLoader(config)
    df = loader.load()

    logger.info("\nBuilding dynamic preprocessor...")
    config.dynamic_label.enabled = True
    preprocessor = UnifiedDynamicPreprocessor(config)
    df = preprocessor.process_dataframe(df)

    # Save
    logger.info(f"\nSaving dynamic preprocessor to {new_path}...")
    preprocessor.save(new_path)

    logger.info("\n" + "=" * 80)
    logger.info("MIGRATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nNew preprocessor saved to: {new_path}")
    logger.info(f"Legacy backup saved to: {backup_path if os.path.exists(old_path) else 'N/A'}")
    logger.info("\nNext steps:")
    logger.info("1. Retrain your models with the new preprocessor")
    logger.info("2. Update API to use unified_preprocessor.pkl")
    logger.info("3. Test inference with new label mappings")


def main():
    parser = argparse.ArgumentParser(
        description="Build and save dynamic preprocessor"
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze the dynamic preprocessing results"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite existing dynamic preprocessor"
    )
    args = parser.parse_args()

    config = Config()

    if args.analyze:
        compare_modes(config)
    else:
        migrate_to_dynamic(config, force=args.force)


if __name__ == "__main__":
    main()
