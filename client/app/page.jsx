"use client";
import { motion } from "framer-motion";
import Link from "next/link";
import HeroSection from "./components/HeroSection";
import Card from "./components/Card";
import Footer from "./components/Footer";

const fadeUp = (d = 0) => ({
  initial: { opacity: 0, y: 28 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, amount: 0.15 },
  transition: { duration: 0.55, delay: d, ease: "easeOut" },
});

/* ---- data ---- */

const features = [
  {
    title: "Vulnerability Classification",
    desc: "Classify buffer overflows, SQL injection, XSS, and 15+ vulnerability types from raw CVE text using deep learning.",
    tags: ["Buffer Overflow", "SQL Injection", "XSS", "RCE"],
    icon: "M12 2L3 7v5c0 5 4 9.6 9 10 5-.4 9-5 9-10V7l-9-5z",
  },
  {
    title: "CVSS Severity Prediction",
    desc: "Predict CVSS v3.1 severity scores — Critical, High, Medium, Low — directly from vulnerability descriptions.",
    tags: ["Critical", "High", "Medium", "Low"],
    icon: "M22 12H18L15 21L9 3L6 12H2",
  },
  {
    title: "CWE Category Mapping",
    desc: "Map vulnerabilities to CWE identifiers for standardized weakness classification and remediation planning.",
    tags: ["CWE-79", "CWE-89", "CWE-120", "CWE-416"],
    icon: "M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z",
  },
];

const pipeline = [
  { step: "01", title: "Data Ingestion",     desc: "Retrieve CVE records from the NVD REST API — descriptions, CVSS metrics, CWE identifiers, and CPE data." },
  { step: "02", title: "Text Preprocessing", desc: "HTML stripping, special-character normalisation, lowercasing, stop-word removal, and domain-aware lemmatisation." },
  { step: "03", title: "Tokenization",       desc: "WordPiece tokenizer for BERT (512 max tokens) and custom word-level tokenizer with GloVe-300d embeddings for LSTM & CNN." },
  { step: "04", title: "Model Training",     desc: "Multi-task learning with shared encoder, task-specific heads, class-weighted loss, SMOTE oversampling, and early stopping." },
  { step: "05", title: "Evaluation",         desc: "Macro-averaged F1, precision, recall, AUC-ROC, confusion matrices, and McNemar's significance test across all tasks." },
  { step: "06", title: "Deployment",         desc: "FastAPI REST endpoint, Redis caching, model quantization, and a React-based analyst dashboard for real-time triage." },
];

const models = [
  { name: "LSTM", f1: "85.9%", params: "2.4 M", desc: "Bidirectional LSTM captures sequential dependencies in CVE text with attention-weighted context vectors.", color: "#999" },
  { name: "CNN",  f1: "88.1%", params: "3.1 M", desc: "Parallel convolutional filters (2/3/4-gram) extract local n-gram patterns from vulnerability descriptions.", color: "#f59e0b" },
  { name: "BERT", f1: "94.7%", params: "110 M", desc: "Fine-tuned bert-base-uncased with discriminative learning rates and multi-task classification heads.", color: "#db0000", best: true },
];

const techStack = ["Python", "TensorFlow", "Keras", "HuggingFace", "FastAPI", "Next.js"];

/* ===================================================================
   PAGE
   =================================================================== */

export default function Home() {
  return (
    <>
      <HeroSection />

      <hr className="section-divide" />

      {/* ========================
          CORE CAPABILITIES
          ======================== */}
      <section className="section-pad">
        <div className="page-w">
          <motion.div className="section-header" {...fadeUp()}>
            <span className="badge-pill">CORE CAPABILITIES</span>
            <h2>Multi-Task Deep Learning Pipeline</h2>
            <p className="text-body text-muted" style={{ maxWidth: 640, margin: "0 auto" }}>
              Three classification tasks solved simultaneously through a shared
              encoder architecture, enabling holistic vulnerability assessment in
              a single forward pass.
            </p>
          </motion.div>

          <div className="grid md:grid-cols-3" style={{ gap: 20 }}>
            {features.map((f, i) => (
              <Card
                key={f.title}
                title={f.title}
                subtitle={f.desc}
                delay={i * 0.1}
                icon={
                  <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                    <path d={f.icon} stroke="#db0000" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                }
              >
                <div className="flex flex-wrap" style={{ gap: 8, marginTop: 12 }}>
                  {f.tags.map((t) => (
                    <span key={t} className="text-small text-muted"
                      style={{ padding: "4px 10px", borderRadius: 8, background: "rgba(255,255,255,.04)" }}>
                      {t}
                    </span>
                  ))}
                </div>
              </Card>
            ))}
          </div>
        </div>
      </section>

      <hr className="section-divide" />

      {/* ========================
          HOW IT WORKS
          ======================== */}
      <section className="section-pad">
        <div className="page-w">
          <motion.div className="section-header" {...fadeUp()}>
            <span className="badge-pill">HOW IT WORKS</span>
            <h2>End-to-End Pipeline</h2>
            <p className="text-body text-muted" style={{ maxWidth: 560, margin: "0 auto" }}>
              From raw NVD JSON to structured threat intelligence in six stages.
            </p>
          </motion.div>

          <div className="grid sm:grid-cols-2 lg:grid-cols-3" style={{ gap: 20 }}>
            {pipeline.map((p, i) => (
              <motion.div
                key={p.step}
                className="glass-card card-inner"
                {...fadeUp(i * 0.07)}
                whileHover={{ scale: 1.03 }}
              >
                <div className="card-step">{p.step}</div>
                <div className="card-title">{p.title}</div>
                <div className="card-desc">{p.desc}</div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      <hr className="section-divide" />

      {/* ========================
          MODEL COMPARISON
          ======================== */}
      <section className="section-pad">
        <div className="page-w">
          <motion.div className="section-header" {...fadeUp()}>
            <span className="badge-pill">DEEP LEARNING MODELS</span>
            <h2>Three Architectures, One Mission</h2>
            <p className="text-body text-muted" style={{ maxWidth: 600, margin: "0 auto" }}>
              Comparing LSTM, CNN, and BERT for multi-task vulnerability analysis
              on 25,000+ CVE descriptions.
            </p>
          </motion.div>

          <div className="grid md:grid-cols-3" style={{ gap: 20 }}>
            {models.map((m, i) => (
              <motion.div
                key={m.name}
                className="glass-card relative"
                style={{
                  padding: 28,
                  ...(m.best ? { borderColor: "rgba(219,0,0,.35)" } : {}),
                }}
                {...fadeUp(i * 0.1)}
                whileHover={{ scale: 1.03 }}
              >
                {m.best && (
                  <span className="absolute badge-pill" style={{ top: 16, right: 16, fontSize: 11, padding: "4px 12px" }}>
                    Best
                  </span>
                )}

                <h3 style={{ color: m.color, marginBottom: 8 }}>{m.name}</h3>
                <p className="text-body text-muted" style={{ marginBottom: 20 }}>{m.desc}</p>

                <div className="flex justify-between" style={{ paddingTop: 20, borderTop: "1px solid rgba(255,255,255,.06)" }}>
                  <div>
                    <div className="text-label text-muted" style={{ marginBottom: 4 }}>F1-Score</div>
                    <div className="font-bold" style={{ fontSize: 22, color: m.color }}>{m.f1}</div>
                  </div>
                  <div>
                    <div className="text-label text-muted" style={{ marginBottom: 4 }}>Params</div>
                    <div className="font-bold" style={{ fontSize: 22 }}>{m.params}</div>
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      <hr className="section-divide" />

      {/* ========================
          TECH STACK
          ======================== */}
      <section className="section-pad">
        <div className="page-w">
          <motion.div className="section-header" {...fadeUp()}>
            <span className="badge-pill">TECHNOLOGY</span>
            <h2>Built With</h2>
          </motion.div>

          <motion.div
            className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6"
            style={{ gap: 16 }}
            {...fadeUp(0.1)}
          >
            {techStack.map((t) => (
              <motion.div
                key={t}
                className="glass-card text-center"
                style={{ padding: "20px 16px" }}
                whileHover={{ scale: 1.06, borderColor: "rgba(219,0,0,.4)" }}
              >
                <p className="text-body font-semibold text-white">{t}</p>
              </motion.div>
            ))}
          </motion.div>
        </div>
      </section>

      <hr className="section-divide" />

      {/* ========================
          CTA
          ======================== */}
      <section className="section-pad" style={{ position: "relative" }}>
        <div style={{
          position: "absolute", inset: 0, pointerEvents: "none",
          background: "radial-gradient(ellipse at center, rgba(219,0,0,.06), transparent 70%)",
        }} />
        <div className="page-w text-center relative" style={{ zIndex: 1 }}>
          <motion.div {...fadeUp()}>
            <h2 style={{ marginBottom: 16 }}>Ready to analyze vulnerabilities?</h2>
            <p className="text-body text-muted" style={{ maxWidth: 580, margin: "0 auto 40px" }}>
              Paste any CVE description and get instant multi-task classification
              powered by our deep learning pipeline.
            </p>
            <Link href="/analyze" className="btn-primary" style={{ fontSize: 16, padding: "16px 40px" }}>
              Start Analyzing
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                <path d="M5 12h14m0 0l-7-7m7 7l-7 7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </Link>
          </motion.div>
        </div>
      </section>

      <Footer />
    </>
  );
}
