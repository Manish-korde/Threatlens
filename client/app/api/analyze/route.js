import { NextResponse } from "next/server";

/**
 * POST /api/analyze
 *
 * Mock vulnerability analysis endpoint.
 * Accepts { text: string } and returns a classification
 * based on simple keyword matching (no real ML).
 */

/* ---- keyword → classification lookup ---- */
const RULES = [
  {
    keywords: ["buffer overflow", "heap overflow", "stack overflow", "out-of-bounds write", "memory corruption"],
    type: "Buffer Overflow",
    severity: "Critical",
    cwe: "CWE-120",
    confidence: 96,
  },
  {
    keywords: ["sql injection", "sqli", "database query", "sql command"],
    type: "SQL Injection",
    severity: "High",
    cwe: "CWE-89",
    confidence: 94,
  },
  {
    keywords: ["cross-site scripting", "xss", "script injection", "reflected xss", "stored xss"],
    type: "Cross-Site Scripting",
    severity: "Medium",
    cwe: "CWE-79",
    confidence: 92,
  },
  {
    keywords: ["remote code execution", "rce", "arbitrary code", "code execution"],
    type: "Remote Code Execution",
    severity: "Critical",
    cwe: "CWE-94",
    confidence: 97,
  },
  {
    keywords: ["authentication", "auth bypass", "unauthorized access", "improper authentication"],
    type: "Authentication Bypass",
    severity: "High",
    cwe: "CWE-287",
    confidence: 91,
  },
  {
    keywords: ["privilege escalation", "privilege", "elevated access"],
    type: "Privilege Escalation",
    severity: "High",
    cwe: "CWE-269",
    confidence: 89,
  },
  {
    keywords: ["denial of service", "dos", "crash", "resource consumption"],
    type: "Denial of Service",
    severity: "Medium",
    cwe: "CWE-400",
    confidence: 88,
  },
  {
    keywords: ["path traversal", "directory traversal", "file inclusion"],
    type: "Path Traversal",
    severity: "High",
    cwe: "CWE-22",
    confidence: 90,
  },
  {
    keywords: ["use-after-free", "use after free", "dangling pointer"],
    type: "Use After Free",
    severity: "Critical",
    cwe: "CWE-416",
    confidence: 95,
  },
  {
    keywords: ["information disclosure", "information leak", "data exposure", "sensitive data"],
    type: "Information Disclosure",
    severity: "Medium",
    cwe: "CWE-200",
    confidence: 87,
  },
];

/* Fallback when nothing matches */
const FALLBACK = {
  type: "Unknown Vulnerability",
  severity: "Medium",
  cwe: "CWE-noinfo",
  confidence: 62,
};

export async function POST(request) {
  try {
    const body = await request.json();
    const text = (body.text || "").toLowerCase();

    if (!text.trim()) {
      return NextResponse.json(
        { error: "Text is required" },
        { status: 400 }
      );
    }

    /* Find the first matching rule */
    const match = RULES.find((r) =>
      r.keywords.some((kw) => text.includes(kw))
    );

    const result = match
      ? { type: match.type, severity: match.severity, cwe: match.cwe, confidence: match.confidence }
      : { ...FALLBACK };

    /* Simulate a short processing delay */
    await new Promise((r) => setTimeout(r, 600));

    return NextResponse.json(result);
  } catch {
    return NextResponse.json(
      { error: "Invalid request body" },
      { status: 400 }
    );
  }
}
