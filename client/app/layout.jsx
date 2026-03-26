import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import Navbar from "./components/Navbar";
import AnimatedBackground from "./components/AnimatedBackground";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata = {
  title: "ThreatLens AI — Deep Learning for Threat Intelligence",
  description: "Automating vulnerability analysis using NLP and deep learning (LSTM, CNN, BERT)",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable}`}>
      <body>
        <AnimatedBackground />
        <Navbar />
        <main className="relative" style={{ zIndex: 10 }}>{children}</main>
      </body>
    </html>
  );
}
