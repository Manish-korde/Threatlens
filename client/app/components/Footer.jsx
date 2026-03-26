import Link from "next/link";

export default function Footer() {
  return (
    <footer style={{ background: "rgba(0,0,0,.9)", borderTop: "1px solid rgba(255,255,255,.06)" }}>
      <div className="page-w" style={{ paddingTop: "60px", paddingBottom: "60px" }}>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-10">
          <div className="col-span-2 md:col-span-1">
            <span className="text-body font-bold text-white">
              Threat<span className="text-accent">Intel</span>
            </span>
            <p className="text-body text-muted mt-2">
              Applied deep learning for threat intelligence using NLP.
            </p>
          </div>

          <div>
            <h4 className="text-body font-semibold mb-3 text-white">Platform</h4>
            <div className="space-y-2 text-body text-muted">
              <Link href="/dashboard" className="block hover:text-accent transition-colors">Dashboard</Link>
              <Link href="/analyze" className="block hover:text-accent transition-colors">Analyze</Link>
            </div>
          </div>

          <div>
            <h4 className="text-body font-semibold mb-3 text-white">Technology</h4>
            <div className="space-y-2 text-body text-muted">
              <p>TensorFlow / Keras</p>
              <p>HuggingFace BERT</p>
              <p>FastAPI</p>
              <p>Next.js</p>
            </div>
          </div>

          <div>
            <h4 className="text-body font-semibold mb-3 text-white">Data Sources</h4>
            <div className="space-y-2 text-body text-muted">
              <p>NVD (NIST)</p>
              <p>CVE Program</p>
              <p>CWE (MITRE)</p>
            </div>
          </div>
        </div>

        <div className="mt-12 pt-6 text-small text-muted text-center"
          style={{ borderTop: "1px solid rgba(255,255,255,.06)" }}>
          CSE Final Year Project 2024-25 — Applied Deep Learning for Threat Intelligence using NLP
        </div>
      </div>
    </footer>
  );
}
