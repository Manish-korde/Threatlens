"use client";
import { useState, useEffect } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Home" },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/analyze", label: "Analyze" },
];

export default function Navbar() {
  const path = usePathname();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const fn = () => setScrolled(window.scrollY > 20);
    window.addEventListener("scroll", fn);
    return () => window.removeEventListener("scroll", fn);
  }, []);

  return (
    <nav className={`navbar ${scrolled ? "navbar-scrolled" : ""}`}>
      <div className="page-w flex h-16 items-center justify-between">
        {/* Logo */}
        <Link href="/" className="flex items-center gap-2">
          <div className="w-9 h-9 rounded-lg flex items-center justify-center" style={{ background: "#db0000" }}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <path d="M12 2L3 7v5c0 5 4 9.6 9 10 5-.4 9-5 9-10V7l-9-5z" stroke="#fff" strokeWidth="2" strokeLinejoin="round" />
            </svg>
          </div>
          <span className="text-body font-bold text-white">
            Threat<span className="text-accent"> Lens</span>
          </span>
        </Link>

        {/* Desktop nav */}
        <div className="hidden md:flex items-center gap-1">
          {links.map((l) => (
            <Link key={l.href} href={l.href} className={`nav-link ${path === l.href ? "nav-link-active" : ""}`}>
              {l.label}
            </Link>
          ))}
        </div>

        {/* Status */}
        <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-full text-small"
          style={{ background: "rgba(255,255,255,.04)", border: "1px solid rgba(255,255,255,.08)" }}>
          <span className="w-2 h-2 rounded-full animate-pulse-red" style={{ background: "#22c55e" }} />
          <span className="text-muted">API Online</span>
        </div>

        {/* Mobile toggle */}
        <button onClick={() => setOpen(!open)} className="md:hidden p-2" aria-label="Menu">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round">
            {open ? <path d="M6 6l12 12M6 18L18 6" /> : <><path d="M4 6h16" /><path d="M4 12h16" /><path d="M4 18h12" /></>}
          </svg>
        </button>
      </div>

      {open && (
        <div className="md:hidden px-5 py-3 space-y-1" style={{ background: "rgba(0,0,0,.95)", borderTop: "1px solid rgba(255,255,255,.06)" }}>
          {links.map((l) => (
            <Link key={l.href} href={l.href} onClick={() => setOpen(false)}
              className={`block px-4 py-3 rounded-lg text-body ${path === l.href ? "text-white" : "text-muted"}`}
              style={path === l.href ? { background: "rgba(255,255,255,.08)" } : {}}>
              {l.label}
            </Link>
          ))}
        </div>
      )}
    </nav>
  );
}
