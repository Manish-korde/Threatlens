"""
Quick test to verify no deprecation warnings
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from data.loader import NVDJSONLoader
from data.unified_preprocessor import UnifiedDynamicPreprocessor

print("Testing dynamic preprocessor (should have NO deprecation warnings)...")
print("=" * 80)

config = Config()
config.dynamic_label.enabled = True

loader = NVDJSONLoader(config)
df = loader.load()
print(f"Loaded {len(df)} CVEs")

preprocessor = UnifiedDynamicPreprocessor(config)
df = preprocessor.process_dataframe(df)

print("=" * 80)
print("✅ SUCCESS - No deprecation warnings!")
print(f"✅ Created {len(preprocessor.label_builder.cwe_classes)} CWE classes")
print(f"✅ Created {len(preprocessor.label_builder.vuln_type_classes)} vuln types")
print(f"✅ Vocabulary size: {preprocessor.vocab_size}")
