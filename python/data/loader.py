"""
NVD JSON loader.

Reads NVD 2.0 JSON feed files from the raw data directory, parses them into
the flat record schema expected by the preprocessor, and returns a combined
DataFrame. Years are discovered dynamically from filenames — drop any
`nvdcve-2.0-<year>.json` (or `nvdcve-2.0-<year>.json.gz`) file into
`data/raw/` and it will be picked up automatically.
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

_YEAR_RE = re.compile(r"nvdcve-2\.0-(\d{4})\.json(?:\.gz)?$", re.IGNORECASE)


class NVDJSONLoader:
    """Loads NVD CVE data from local JSON 2.0 feed files."""

    def __init__(self, config: Config):
        self.config = config.data
        self.raw_dir = self.config.raw_data_dir

    # ------------------------------------------------------------------ #
    #  Discovery
    # ------------------------------------------------------------------ #

    def discover_files(self) -> List[str]:
        """Return sorted list of NVD JSON feed files present in raw_dir."""
        patterns = [
            os.path.join(self.raw_dir, "nvdcve-2.0-*.json"),
            os.path.join(self.raw_dir, "nvdcve-2.0-*.json.gz"),
        ]
        found: List[str] = []
        for pat in patterns:
            found.extend(glob.glob(pat))

        # Keep only files whose name encodes a year
        keyed = []
        for path in found:
            m = _YEAR_RE.search(os.path.basename(path))
            if m:
                keyed.append((int(m.group(1)), path))
        keyed.sort()
        return [p for _, p in keyed]

    # ------------------------------------------------------------------ #
    #  Loading
    # ------------------------------------------------------------------ #

    def load(
        self,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Load all discovered NVD JSON files into a combined DataFrame.

        Args:
            start_year: Optional inclusive lower bound on year.
            end_year: Optional inclusive upper bound on year.

        Returns:
            Combined DataFrame of parsed CVE records.
        """
        files = self.discover_files()
        if not files:
            raise FileNotFoundError(
                f"No NVD JSON files found in {self.raw_dir}. "
                f"Expected files named 'nvdcve-2.0-<year>.json'."
            )

        all_records: List[Dict] = []
        years_loaded: List[int] = []

        for path in files:
            year = int(_YEAR_RE.search(os.path.basename(path)).group(1))
            if start_year is not None and year < start_year:
                continue
            if end_year is not None and year > end_year:
                continue

            logger.info(f"Loading {os.path.basename(path)} ...")
            data = self._read_json(path)
            vulnerabilities = data.get("vulnerabilities", [])

            year_records = 0
            for item in vulnerabilities:
                record = self._parse_cve(item.get("cve", {}))
                if record:
                    all_records.append(record)
                    year_records += 1

            years_loaded.append(year)
            logger.info(f"  Year {year}: parsed {year_records} records")

        if not all_records:
            raise RuntimeError(
                f"No CVE records parsed from {len(files)} JSON file(s). "
                f"Check the file format."
            )

        df = pd.DataFrame(all_records)
        df = df.drop_duplicates(subset=["cve_id"], keep="last").reset_index(drop=True)

        logger.info(
            f"Loaded {len(df)} unique CVE records across years "
            f"{min(years_loaded)}–{max(years_loaded)}"
        )
        return df

    @staticmethod
    def _read_json(path: str) -> Dict:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------------ #
    #  Parsing (NVD JSON 2.0 schema)
    # ------------------------------------------------------------------ #

    def _parse_cve(self, cve: Dict) -> Optional[Dict]:
        """Parse a single CVE JSON record into a flat dictionary."""
        cve_id = cve.get("id", "")

        descriptions = cve.get("descriptions", [])
        description = ""
        for desc in descriptions:
            if desc.get("lang") == "en":
                description = desc.get("value", "")
                break
        if not description:
            return None

        desc_lower = description.lower()
        if desc_lower.startswith("** reserved **") or desc_lower.startswith("** reject **"):
            return None

        cvss_score = None
        cvss_severity = None
        attack_vector = None
        attack_complexity = None
        confidentiality_impact = None
        integrity_impact = None
        availability_impact = None

        metrics = cve.get("metrics", {})
        cvss_list = (
            metrics.get("cvssMetricV31")
            or metrics.get("cvssMetricV30")
            or []
        )

        if cvss_list:
            primary = next(
                (m for m in cvss_list if m.get("type") == "Primary"),
                cvss_list[0],
            )
            cvss_data = primary.get("cvssData", {})
            cvss_score = cvss_data.get("baseScore")
            cvss_severity = cvss_data.get("baseSeverity")
            attack_vector = cvss_data.get("attackVector")
            attack_complexity = cvss_data.get("attackComplexity")
            confidentiality_impact = cvss_data.get("confidentialityImpact")
            integrity_impact = cvss_data.get("integrityImpact")
            availability_impact = cvss_data.get("availabilityImpact")

        if cvss_score is None:
            cvss_v2_list = metrics.get("cvssMetricV2", [])
            if cvss_v2_list:
                v2_data = cvss_v2_list[0].get("cvssData", {})
                cvss_score = v2_data.get("baseScore")
                cvss_severity = cvss_v2_list[0].get("baseSeverity", "MEDIUM")

        cwe_ids: List[str] = []
        for weakness in cve.get("weaknesses", []):
            for desc in weakness.get("description", []):
                val = desc.get("value", "")
                if val.startswith("CWE-") and val != "CWE-noinfo":
                    cwe_ids.append(val)
        primary_cwe = cwe_ids[0] if cwe_ids else "NVD-CWE-Other"

        affected_products: List[str] = []
        for config_node in cve.get("configurations", []):
            for node in config_node.get("nodes", []):
                for cpe_match in node.get("cpeMatch", []):
                    affected_products.append(cpe_match.get("criteria", ""))

        return {
            "cve_id": cve_id,
            "description": description,
            "cvss_score": cvss_score,
            "cvss_severity": cvss_severity,
            "attack_vector": attack_vector,
            "attack_complexity": attack_complexity,
            "confidentiality_impact": confidentiality_impact,
            "integrity_impact": integrity_impact,
            "availability_impact": availability_impact,
            "primary_cwe": primary_cwe,
            "all_cwe_ids": ";".join(cwe_ids),
            "affected_products": ";".join(affected_products[:5]),
            "published": cve.get("published", ""),
        }

    # ------------------------------------------------------------------ #
    #  Stats
    # ------------------------------------------------------------------ #

    def get_dataset_stats(self, df: pd.DataFrame) -> Dict:
        """Log and return summary statistics of the loaded dataset."""
        stats = {
            "total_records": len(df),
            "date_range": f"{df['published'].min()} to {df['published'].max()}",
            "with_cvss": int(df["cvss_score"].notna().sum()),
            "with_cwe": int((df["primary_cwe"] != "NVD-CWE-Other").sum()),
            "unique_cwes": int(df["primary_cwe"].nunique()),
            "severity_distribution": df["cvss_severity"].value_counts().to_dict(),
        }
        for key, val in stats.items():
            logger.info(f"  {key}: {val}")
        return stats
