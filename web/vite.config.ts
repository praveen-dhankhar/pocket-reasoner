import { defineConfig } from "vite";

// Dev only: serve local-models/ (git-ignored) at the site root, so a local MLC build can be
// tested before it is uploaded. `vite build` copies nothing from it into dist/.
export default defineConfig(({ command }) => ({
  publicDir: command === "serve" ? "local-models" : false,
}));
