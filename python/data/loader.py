"""
NVD JSON Loader
===============
Reads the official NIST NVD 2.0 JSON feed files from data/raw/ and converts
each CVE record into a flat dictionary that the preprocessor can work with.

JSON structure we care about (per CVE entry):
  vulnerabilities[].cve
    .id                          → cve_id
    .descriptions[lang=en].value → description  ← the text the model learns from
    .metrics
      .cvssMetricV31 / V30 / V40 / V2  → cvss_score, cvss_severity, attack_vector ...
    .weaknesses[].description[].value  → primary_cwe  (e.g. "CWE-89")
    .published                         → published date

Priority for CVSS metrics (highest to lowest):
  1. cvssMetricV31  (most common, most reliable)
  2. cvssMetricV30
  3. cvssMetricV40  (newer format, used as fallback)
  4. cvssMetricV2   (old format, last resort for score only)

Within each metric version, we prefer the "Primary" source (nvd@nist.gov)
over "Secondary" (the CNA who reported it), because NVD's analysis is
more consistent.
"""

import glob
import gzip
import json
import logging
import os
import re
from typing import Dict, List, Optional

import pandas as pd

from config import Config

logger = logging.getLogger(__name__)

# Matches filenames like nvdcve-2.0-2024.json or nvdcve-2.0-2024.json.gz
_YEAR_RE = re.compile(r"nvdcve-2\.0-(\d{4})\.json(?:\.gz)?$", re.IGNORECASE)


class NVDJSONLoader:
    """Loads NVD CVE data from local JSON 2.0 feed files."""

    def __init__(self, config: Config):
        self.config = config.data
        self.raw_dir = self.config.raw_data_dir

    # ------------------------------------------------------------------ #
    #  File discovery
    # ------------------------------------------------------------------ #

    def discover_files(self) -> List[str]:
        """
        Scan data/raw/ for NVD JSON files and return them sorted by year.
        Supports both plain .json and gzip-compressed .json.gz files.
        """
        # Define search patterns for both plain and compressed JSON files
        # The * wildcard will match any year (e.g., 2023, 2024, etc.)
        patterns = [
            os.path.join(self.raw_dir, "nvdcve-2.0-*.json"),
            os.path.join(self.raw_dir, "nvdcve-2.0-*.json.gz"),
        ]
        
        # Collect all matching files from both patterns
        found: List[str] = []
        for pat in patterns:
            found.extend(glob.glob(pat))  # glob.glob returns list of paths matching pattern

        # Extract year from filename and pair it with the path for sorting
        # Only keep files whose name contains a valid year (4 digits)
        keyed = []
        for path in found:
            # Extract just the filename from the full path
            m = _YEAR_RE.search(os.path.basename(path))
            if m:
                # m.group(1) extracts the year from the regex capture group
                # Store as (year_int, full_path) tuple for sorting
                keyed.append((int(m.group(1)), path))
        
        # Sort by year (first element of tuple) in ascending order
        keyed.sort()
        
        # Return just the paths (discard the year used for sorting)
        return [p for _, p in keyed]

    # ------------------------------------------------------------------ #
    #  Main load entry point
    # ------------------------------------------------------------------ #

    def load(
        self,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Load all discovered NVD JSON files into a single combined DataFrame.

        Each row = one CVE with these columns:
          cve_id, description, cvss_score, cvss_severity, attack_vector,
          attack_complexity, confidentiality_impact, integrity_impact,
          availability_impact, primary_cwe, all_cwe_ids,
          affected_products, published

        Duplicate cve_ids (same CVE in multiple year files) are de-duplicated,
        keeping the most recent entry.
        """
        # Step 1: Find all NVD JSON files in the data/raw/ directory
        files = self.discover_files()
        if not files:
            raise FileNotFoundError(
                f"No NVD JSON files found in {self.raw_dir}. "
                f"Expected files named 'nvdcve-2.0-<year>.json'."
            )

        # Initialize containers for all parsed CVE records
        all_records: List[Dict] = []  # Will hold all CVE dictionaries
        years_loaded: List[int] = []  # Track which years we actually loaded

        # Step 2: Process each JSON file one by one
        for path in files:
            # Extract the year from the filename (e.g., "2024" from "nvdcve-2.0-2024.json")
            year = int(_YEAR_RE.search(os.path.basename(path)).group(1))

            # Skip this file if it's outside the requested year range
            # This allows training on a subset like --start-year 2024 --end-year 2025
            if start_year is not None and year < start_year:
                continue
            if end_year is not None and year > end_year:
                continue

            logger.info(f"Loading {os.path.basename(path)} ...")
            
            # Read and parse the JSON file (handles both .json and .json.gz)
            data = self._read_json(path)

            # The NVD JSON 2.0 format has a top-level "vulnerabilities" array
            # Each element is a dict with a "cve" key containing the actual CVE data
            vulnerabilities = data.get("vulnerabilities", [])

            # Step 3: Parse each CVE entry in this year's file
            year_records = 0
            for item in vulnerabilities:
                # Extract the nested "cve" object and parse it into a flat dict
                record = self._parse_cve(item.get("cve", {}))
                
                # _parse_cve returns None for reserved/rejected CVEs or missing descriptions
                # Only keep valid, usable CVE records
                if record:
                    all_records.append(record)
                    year_records += 1

            # Track this year and log how many records we got from it
            years_loaded.append(year)
            logger.info(f"  Year {year}: parsed {year_records} records")

        # Step 4: Validate that we actually got some data
        if not all_records:
            raise RuntimeError(
                f"No CVE records parsed from {len(files)} JSON file(s). "
                f"Check the file format."
            )

        # Step 5: Convert list of dicts into a pandas DataFrame for easier manipulation
        df = pd.DataFrame(all_records)
        
        # De-duplicate: The same CVE can appear in multiple year files if NVD updated it
        # Example: CVE-2023-1234 might appear in both 2023.json and 2024.json if it was modified
        # We keep="last" to get the most recent version of each CVE
        df = df.drop_duplicates(subset=["cve_id"], keep="last").reset_index(drop=True)

        # Log summary of what we loaded
        logger.info(
            f"Loaded {len(df)} unique CVE records across years "
            f"{min(years_loaded)}–{max(years_loaded)}"
        )
        return df

    # ------------------------------------------------------------------ #
    #  File reading
    # ------------------------------------------------------------------ #

    @staticmethod
    def _read_json(path: str) -> Dict:
        """Read a plain or gzip-compressed JSON file.
        
        This method automatically detects if the file is compressed by checking
        the file extension. Gzip compression saves disk space for large NVD files.
        """
        # Check if file is gzip-compressed by extension
        if path.endswith(".gz"):
            # Open as gzip, "rt" = read text mode (not binary)
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        # Plain JSON file
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------------ #
    #  CVE parsing
    # ------------------------------------------------------------------ #

    def _parse_cve(self, cve: Dict) -> Optional[Dict]:
        """
        Parse one CVE JSON object into a flat dict.

        Returns None if:
          - No English description exists
          - Description is a placeholder ("** RESERVED **" / "** REJECT **")
        """
        # Extract the CVE identifier (e.g., "CVE-2024-1234")
        cve_id = cve.get("id", "")

        # --- Step 1: Extract the English description (this is what the model learns from) ---
        # The NVD JSON has descriptions in multiple languages
        # descriptions = [{"lang": "en", "value": "..."}, {"lang": "es", "value": "..."}]
        # We only want the English one for our NLP model
        description = ""
        for desc in cve.get("descriptions", []):
            if desc.get("lang") == "en":
                description = desc.get("value", "")
                break  # Found English, stop searching

        # If there's no English description, this CVE is unusable for our model
        if not description:
            return None

        # Skip placeholder entries that NVD uses for reserved/rejected CVEs
        # Example: "** RESERVED ** This candidate has been reserved by an organization..."
        # These don't contain real vulnerability information
        desc_lower = description.lower()
        if desc_lower.startswith("** reserved **") or desc_lower.startswith("** reject **"):
            return None

        # --- Step 2: Extract CVSS metrics (severity scoring) ---
        # CVSS = Common Vulnerability Scoring System (0.0 to 10.0 scale)
        # Different versions exist: v2 (old), v3.0, v3.1 (most common), v4.0 (newest)
        # We try each version in priority order and stop at the first one found.
        # Within each version we prefer the "Primary" source (nvd@nist.gov) over
        # "Secondary" (the CNA who reported it), because NVD's analysis is more consistent.
        
        # Initialize all CVSS fields to None (will be filled if available)
        cvss_score = None              # Float 0.0-10.0, e.g., 7.5
        cvss_severity = None           # String: "LOW", "MEDIUM", "HIGH", "CRITICAL"
        attack_vector = None           # "NETWORK", "ADJACENT", "LOCAL", "PHYSICAL"
        attack_complexity = None       # "LOW" or "HIGH"
        confidentiality_impact = None  # "NONE", "LOW", "HIGH"
        integrity_impact = None        # "NONE", "LOW", "HIGH"
        availability_impact = None     # "NONE", "LOW", "HIGH"

        # The "metrics" object contains all CVSS versions for this CVE
        metrics = cve.get("metrics", {})

        # Priority 1 & 2: CVSSv3.1 then CVSSv3.0 — most complete and consistent
        # Try v3.1 first, fall back to v3.0 if not present
        # Both versions have the same structure, so we can handle them together
        cvss_v3_list = metrics.get("cvssMetricV31") or metrics.get("cvssMetricV30") or []
        if cvss_v3_list:
            # Each CVE can have multiple CVSS scores from different sources
            # "Primary" = NVD's official analysis (most reliable)
            # "Secondary" = score from the CNA (company/org that reported the CVE)
            # We prefer Primary, but use the first available if no Primary exists
            entry = next(
                (m for m in cvss_v3_list if m.get("type") == "Primary"),
                cvss_v3_list[0],  # fall back to first entry if no Primary
            )
            
            # Extract all the CVSS fields from the cvssData object
            d = entry.get("cvssData", {})
            cvss_score = d.get("baseScore")                      # e.g., 7.5
            cvss_severity = d.get("baseSeverity")                # e.g., "HIGH"
            attack_vector = d.get("attackVector")                # e.g., "NETWORK"
            attack_complexity = d.get("attackComplexity")        # e.g., "LOW"
            confidentiality_impact = d.get("confidentialityImpact")  # e.g., "HIGH"
            integrity_impact = d.get("integrityImpact")          # e.g., "NONE"
            availability_impact = d.get("availabilityImpact")    # e.g., "HIGH"

        # Priority 3: CVSSv4.0 — newer format, used when v3 is absent
        # Only check v4.0 if we didn't find a v3 score above
        # v4.0 uses different field names (vulnConfidentialityImpact instead of confidentialityImpact)
        if cvss_score is None:
            cvss_v4_list = metrics.get("cvssMetricV40") or []
            if cvss_v4_list:
                # Same Primary vs Secondary preference as v3
                entry = next(
                    (m for m in cvss_v4_list if m.get("type") == "Primary"),
                    cvss_v4_list[0],
                )
                d = entry.get("cvssData", {})
                cvss_score = d.get("baseScore")
                cvss_severity = d.get("baseSeverity")
                attack_vector = d.get("attackVector")
                attack_complexity = d.get("attackComplexity")
                
                # v4.0 splits impact into "vuln" (vulnerable system) and "sub" (subsequent systems)
                # We use the "vuln" scope since that's the directly affected system
                confidentiality_impact = d.get("vulnConfidentialityImpact")
                integrity_impact = d.get("vulnIntegrityImpact")
                availability_impact = d.get("vulnAvailabilityImpact")

        # Priority 4: CVSSv2 — old format, last resort
        # Only use if no v3 or v4 score exists (rare for recent CVEs)
        # v2 has a different structure: severity is outside cvssData
        if cvss_score is None:
            cvss_v2_list = metrics.get("cvssMetricV2") or []
            if cvss_v2_list:
                d = cvss_v2_list[0].get("cvssData", {})
                cvss_score = d.get("baseScore")
                # In v2, severity is at the metric level, not inside cvssData
                # Default to "MEDIUM" if missing
                cvss_severity = cvss_v2_list[0].get("baseSeverity", "MEDIUM")

        # --- Step 3: Extract CWE (Common Weakness Enumeration) categories ---
        # CWE is a taxonomy of software weaknesses (e.g., CWE-79 = XSS, CWE-89 = SQL Injection)
        # The JSON structure: weaknesses = [{source, type, description:[{lang, value}]}]
        # We collect all CWE-* identifiers and use the first as the primary label
        cwe_ids: List[str] = []
        for weakness in cve.get("weaknesses", []):
            # Each weakness has multiple language descriptions
            for desc in weakness.get("description", []):
                val = desc.get("value", "")  # e.g., "CWE-79", "CWE-89"
                # Only keep valid CWE identifiers (skip "CWE-noinfo" which means unknown)
                if val.startswith("CWE-") and val != "CWE-noinfo":
                    cwe_ids.append(val)
        
        # Use the first CWE as the primary label, or "NVD-CWE-Other" if none exist
        primary_cwe = cwe_ids[0] if cwe_ids else "NVD-CWE-Other"

        # --- Step 4: Extract affected products (CPE strings) ---
        # CPE = Common Platform Enumeration (standardized product identifiers)
        # Example: "cpe:2.3:a:apache:http_server:2.4.49:*:*:*:*:*:*:*"
        # We collect up to 5 to avoid bloating the dataset with huge product lists
        affected_products: List[str] = []
        for config_node in cve.get("configurations", []):
            for node in config_node.get("nodes", []):
                for cpe_match in node.get("cpeMatch", []):
                    # The "criteria" field contains the CPE string
                    affected_products.append(cpe_match.get("criteria", ""))

        # --- Step 5: Return a flat dictionary with all extracted fields ---
        # This dict becomes one row in the pandas DataFrame
        return {
            "cve_id": cve_id,                     # e.g., "CVE-2024-1234"
            "description": description,           # Raw English text → this is the NLP model input
            "cvss_score": cvss_score,             # Float 0.0-10.0, e.g., 7.5
            "cvss_severity": cvss_severity,       # "LOW"/"MEDIUM"/"HIGH"/"CRITICAL"
            "attack_vector": attack_vector,       # "NETWORK"/"ADJACENT"/"LOCAL"/"PHYSICAL"
            "attack_complexity": attack_complexity,  # "LOW" or "HIGH"
            "confidentiality_impact": confidentiality_impact,  # "NONE"/"LOW"/"HIGH"
            "integrity_impact": integrity_impact,              # "NONE"/"LOW"/"HIGH"
            "availability_impact": availability_impact,        # "NONE"/"LOW"/"HIGH"
            "primary_cwe": primary_cwe,           # e.g., "CWE-89" (SQL Injection)
            "all_cwe_ids": ";".join(cwe_ids),     # All CWEs joined, e.g., "CWE-74;CWE-89"
            "affected_products": ";".join(affected_products[:5]),  # CPE strings (max 5)
            "published": cve.get("published", ""),  # ISO timestamp, e.g., "2024-01-15T10:30:00"
        }

    # ------------------------------------------------------------------ #
    #  Stats helper (used by main.py after loading)
    # ------------------------------------------------------------------ #

    def get_dataset_stats(self, df: pd.DataFrame) -> Dict:
        """Log and return summary statistics of the loaded dataset.
        
        This is called by main.py after loading to give you a quick overview
        of what data you're working with.
        """
        stats = {
            "total_records": len(df),  # Total number of CVEs loaded
            "date_range": f"{df['published'].min()} to {df['published'].max()}",  # Earliest to latest CVE
            "with_cvss": int(df["cvss_score"].notna().sum()),  # How many have CVSS scores
            "with_cwe": int((df["primary_cwe"] != "NVD-CWE-Other").sum()),  # How many have known CWE
            "unique_cwes": int(df["primary_cwe"].nunique()),  # Number of distinct CWE categories
            "severity_distribution": df["cvss_severity"].value_counts().to_dict(),  # Count per severity level
        }
        # Log each stat to the console/log file
        for key, val in stats.items():
            logger.info(f"  {key}: {val}")
        return stats
