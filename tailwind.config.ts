import type { Config } from "tailwindcss";

// Palette is grounded in the trade's own materials. See src/config/design notes
// and the phase 1 plan: cast iron, PVC, locator sonde LCD, low-light camera feed,
// and rust. Deliberately not a cream/serif/terracotta layout and not a near-black
// page with a single acid accent.
const config: Config = {
  content: [
    "./src/app/**/*.{ts,tsx}",
    "./src/components/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        iron: "#1E2A30", // cast iron: text, headings, housing outlines
        pipe: "#EDF1F0", // PVC/pipe cool grey-white: page background
        sonde: "#F3A712", // locator LCD amber: primary action + readout digits
        signal: "#147045", // locator "signal found" green: success, in-area (dark enough for text contrast)
        rust: "#B23A2E", // rust on cast iron: error, fail-closed, urgency
        slate: "#16323A", // wet pipe interior: dark instrument panels
      },
      fontFamily: {
        display: ["var(--font-display)", "system-ui", "sans-serif"],
        body: ["var(--font-body)", "system-ui", "sans-serif"],
        mono: [
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Consolas",
          "monospace",
        ],
      },
      fontSize: {
        hero: ["2.25rem", { lineHeight: "1.05", letterSpacing: "-0.01em" }],
        "hero-lg": ["3.25rem", { lineHeight: "1.03", letterSpacing: "-0.015em" }],
        readout: ["1.125rem", { lineHeight: "1.2", letterSpacing: "0.02em" }],
        "readout-lg": ["1.375rem", { lineHeight: "1.2", letterSpacing: "0.02em" }],
      },
      borderRadius: {
        chip: "0.375rem",
      },
    },
  },
  plugins: [],
};

export default config;
