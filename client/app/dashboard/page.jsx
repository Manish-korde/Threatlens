"use client";
import { motion } from "framer-motion";
import Footer from "../components/Footer";

const fadeUp = (d = 0) => ({
  initial: { opacity: 0, y: 24 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.5, delay: d, ease: "easeOut" },
});

const stats = [
  { label: "Total CVEs", value: "25,847", change: "+128 today" },
  { label: "Critical",   value: "3,291",  change: "12.7%" },
  { label: "High",       value: "8,104",  change: "31.4%" },
  { label: "Models Active", value: "3 / 3", change: "BERT, CNN, LSTM" },
];

const recentCVEs = [
  { id: "CVE-2024-21887", type: "Authentication Bypass",   severity: "Critical", cwe: "CWE-287" },
  { id: "CVE-2024-20253", type: "Remote Code Execution",   severity: "Critical", cwe: "CWE-94" },
  { id: "CVE-2024-0056",  type: "Information Disclosure",  severity: "Medium",   cwe: "CWE-200" },
  { id: "CVE-2024-1086",  type: "Use After Free",          severity: "High",     cwe: "CWE-416" },
  { id: "CVE-2024-23897", type: "Path Traversal",           severity: "High",     cwe: "CWE-22" },
];

const sevColor = { Critical: "#ff4444", High: "#f59e0b", Medium: "#3b82f6", Low: "#22c55e" };

export default function DashboardPage() {
  return (
    <>
      <section className="min-h-screen" style={{ paddingTop: 120, paddingBottom: 80 }}>
        <div className="page-w">
          {/* Header */}
          <motion.div style={{ marginBottom: 48 }} {...fadeUp()}>
            <h1>
              <span className="text-white">Threat </span>
              <span className="text-gradient-red">Dashboard</span>
            </h1>
            <p className="text-body text-muted" style={{ marginTop: 8 }}>
              Real-time vulnerability intelligence overview.
            </p>
          </motion.div>

          {/* Stat cards */}
          <div className="grid sm:grid-cols-2 lg:grid-cols-4" style={{ gap: 20, marginBottom: 48 }}>
            {stats.map((s, i) => (
              <motion.div key={s.label} className="dashboard-card" {...fadeUp(i * 0.07)}>
                <div className="text-label text-muted" style={{ marginBottom: 8 }}>{s.label}</div>
                <div className="font-bold text-white" style={{ fontSize: 32, lineHeight: 1.1 }}>{s.value}</div>
                <div className="text-small text-muted" style={{ marginTop: 8 }}>{s.change}</div>
              </motion.div>
            ))}
          </div>

          {/* Table */}
          <motion.div className="glass-card overflow-hidden" {...fadeUp(0.3)}>
            <div style={{ padding: "20px 28px", borderBottom: "1px solid rgba(255,255,255,.06)" }}>
              <div className="card-title">Recent Vulnerability Classifications</div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left">
                <thead>
                  <tr style={{ borderBottom: "1px solid rgba(255,255,255,.06)" }}>
                    {["CVE ID", "Type", "Severity", "CWE"].map((h) => (
                      <th key={h} className="text-label text-muted" style={{ padding: "14px 28px" }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {recentCVEs.map((c) => (
                    <tr key={c.id} className="transition-colors hover:bg-white/[.02]"
                      style={{ borderBottom: "1px solid rgba(255,255,255,.04)" }}>
                      <td className="text-body font-semibold text-white" style={{ padding: "16px 28px", fontFamily: "var(--font-mono, monospace)" }}>{c.id}</td>
                      <td className="text-body text-muted" style={{ padding: "16px 28px" }}>{c.type}</td>
                      <td style={{ padding: "16px 28px" }}>
                        <span className="text-small font-semibold" style={{ color: sevColor[c.severity], display: "inline-flex", alignItems: "center", gap: 8 }}>
                          <span style={{ width: 8, height: 8, borderRadius: "50%", background: sevColor[c.severity] }} />
                          {c.severity}
                        </span>
                      </td>
                      <td className="text-body text-muted" style={{ padding: "16px 28px", fontFamily: "var(--font-mono, monospace)" }}>{c.cwe}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </motion.div>
        </div>
      </section>
      <Footer />
    </>
  );
}
