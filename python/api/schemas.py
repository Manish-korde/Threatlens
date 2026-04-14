"""
Pydantic schemas for the vulnerability analysis REST API.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class VulnerabilityInput(BaseModel):
    """Input schema for a single vulnerability analysis request."""
    description: str = Field(
        ...,
        min_length=10,
        description="Textual description of the vulnerability (CVE description).",
        json_schema_extra={
            "examples": [
                "A buffer overflow vulnerability in Apache HTTP Server 2.4.51 allows "
                "remote attackers to execute arbitrary code via a crafted HTTP request."
            ]
        },
    )
    cve_id: Optional[str] = Field(None, description="Optional CVE identifier.")


class BatchInput(BaseModel):
    """Input schema for batch vulnerability analysis."""
    descriptions: List[VulnerabilityInput] = Field(
        ..., min_length=1, max_length=100
    )


class TaskPrediction(BaseModel):
    """Prediction result for a single classification task."""
    label: str
    confidence: float
    all_scores: Dict[str, float]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_type: str
