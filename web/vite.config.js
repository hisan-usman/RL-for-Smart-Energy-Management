import { defineConfig } from "vite";
export default defineConfig({
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return;
          if (
            ["/react/", "/react-dom/", "/scheduler/"].some((name) =>
              id.includes(name),
            )
          )
            return "react-vendor";
          return "charts-vendor";
        },
      },
    },
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8501",
      "/download": "http://127.0.0.1:8501",
    },
  },
});
