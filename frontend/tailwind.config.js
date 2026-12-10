/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#101820",
        panel: "#17232d",
        accent: "#b7f34a",
        muted: "#8797a4"
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["SFMono-Regular", "Consolas", "monospace"]
      },
      boxShadow: {
        card: "0 16px 50px rgba(0, 0, 0, 0.18)"
      }
    }
  },
  plugins: []
};
