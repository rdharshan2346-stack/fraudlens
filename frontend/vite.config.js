import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // The data file imports results/final.csv and README.md from the repo root.
    fs: { allow: ['.', '../results', '../README.md'] },
    // Ready for the real API: fetch('/api/predict') reaches FastAPI without needing CORS.
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', rewrite: (path) => path.replace(/^\/api/, '') },
    },
  },
})
