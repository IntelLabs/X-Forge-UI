import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run build` writes straight into the Python package, which serves it.
// `npm run dev` proxies /api to a running `xe-forge-ui` on :8765.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../xe_forge_ui/static", emptyOutDir: true, chunkSizeWarningLimit: 4000 },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
