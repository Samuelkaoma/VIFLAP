/// <reference types="vitest" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    // Bound to loopback. The interface displays evidence about identified
    // individuals, and a development server listening on every interface is a
    // disclosure waiting for someone to be on the same network.
    host: '127.0.0.1',
    // The page calls its own address and this passes the call on. The service
    // therefore needs no permission for other websites to read its answers.
    proxy: Object.fromEntries(
      ['/api', '/health', '/ping'].map((path) => [
        path,
        process.env.VIFLAP_API_TARGET ?? 'http://127.0.0.1:8000',
      ]),
    ),
  },
  build: { outDir: 'dist', sourcemap: true },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.{ts,tsx}'],
  },
});
