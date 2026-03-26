import AnalyzerForm from "../components/AnalyzerForm";
import Footer from "../components/Footer";

export const metadata = {
  title: "Analyze — ThreatLens AI",
  description: "Paste a vulnerability description and get instant classification.",
};

export default function AnalyzePage() {
  return (
    <>
      <section className="min-h-screen" style={{ paddingTop: 120, paddingBottom: 80 }}>
        <div className="page-w">
          <div className="section-header">
            <span className="badge-pill">VULNERABILITY ANALYZER</span>
            <h1>
              <span className="text-white">Analyze </span>
              <span className="text-gradient-red">Vulnerabilities</span>
            </h1>
            <p className="text-body text-muted" style={{ maxWidth: 600, margin: "0 auto" }}>
              Paste any CVE or vulnerability description below. The system classifies
              it by type, predicts CVSS severity, and maps the CWE category using
              deep learning models.
            </p>
          </div>
          <AnalyzerForm />
        </div>
      </section>
      <Footer />
    </>
  );
}
