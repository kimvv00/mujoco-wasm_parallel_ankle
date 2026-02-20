import { defineConfig } from 'vite';

// Prevent ENOSPC / watcher explosions when large folders (like python venvs) exist.
export default defineConfig({
  server: {
    watch: {
      ignored: [
        '**/.venv/**',
        '**/dist/**',
      ],
    },
  },
});
