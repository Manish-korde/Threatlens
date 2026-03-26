"use client";
import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

const SAMPLES = [
  "A buffer overflow vulnerability in the HTTP server component of Apache 2.4.49 allows remote attackers to execute arbitrary code via crafted request headers.",
  "SQL injection vulnerability in the login endpoint of WordPress plugin Contact Form 7 before 5.7 allows unauthenticated attackers to extract database contents via the email parameter.",
  "Cross-site scripting (XSS) vulnerability in the search functionality of Jira Server before 8.20.3 allows remote attackers to inject arbitrary web script via the query parameter.",
  "An improper authentication vulnerability in FortiOS SSL VPN allows a remote unauthenticated attacker to gain access to the network via specially crafted HTTP requests.",
];

export default function AnalyzerForm() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const analyze = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.trim() }),
      });
      if (!res.ok) throw new Error();
      setResult(await res.json());
    } catch {
      setError("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const loadSample = () => {
    setText(SAMPLES[Math.floor(Math.random() * SAMPLES.length)]);
    setResult(null);
  };

  const badgeClass = (s) =>
    ({ Critical: "badge-critical", High: "badge-high", Medium: "badge-medium", Low: "badge-low" })[s] || "badge-medium";

  return (
    <div className="max-w-3xl mx-auto">
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste a CVE / vulnerability description here..."
        rows={5}
        className="input-dark mb-4"
      />

      <div className="flex flex-wrap items-center gap-3 mb-8">
        <button onClick={analyze} disabled={loading || !text.trim()} className="btn-primary">
          {loading ? (
            <>
              <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" strokeDasharray="31.4 31.4" />
              </svg>
              Analyzing...
            </>
          ) : (
            <>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <path d="M22 12H18L15 21L9 3L6 12H2" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              Analyze
            </>
          )}
        </button>
        <button onClick={loadSample} className="btn-secondary">Load Sample</button>
      </div>

      {error && (
        <div className="rounded-xl px-5 py-3 text-body mb-6"
          style={{ background: "rgba(219,0,0,.1)", border: "1px solid rgba(219,0,0,.3)", color: "#ff4444" }}>
          {error}
        </div>
      )}

      <AnimatePresence>
        {result && (
          <motion.div className="glass-card p-8"
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.5 }}>
            <h3 className="mb-6" style={{ fontSize: "18px" }}>Analysis Result</h3>

            <div className="grid sm:grid-cols-3 gap-6">
              <div>
                <p className="text-label text-muted mb-2">Vulnerability Type</p>
                <p className="text-body font-bold text-white" style={{ fontSize: "20px" }}>{result.type}</p>
              </div>
              <div>
                <p className="text-label text-muted mb-2">Severity</p>
                <span className={`result-badge ${badgeClass(result.severity)}`}>{result.severity}</span>
              </div>
              <div>
                <p className="text-label text-muted mb-2">CWE Category</p>
                <p className="text-accent font-bold" style={{ fontSize: "20px", fontFamily: "var(--font-mono, monospace)" }}>{result.cwe}</p>
              </div>
            </div>

            {result.confidence && (
              <div className="mt-8 pt-6" style={{ borderTop: "1px solid rgba(255,255,255,.06)" }}>
                <div className="flex justify-between text-small text-muted mb-2">
                  <span>Model Confidence</span>
                  <span>{result.confidence}%</span>
                </div>
                <div className="w-full h-2 rounded-full" style={{ background: "rgba(255,255,255,.06)" }}>
                  <motion.div className="h-full rounded-full" style={{ background: "#db0000" }}
                    initial={{ width: 0 }} animate={{ width: `${result.confidence}%` }}
                    transition={{ duration: 1, delay: 0.3 }} />
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
