import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  return {
    plugins: [react()],
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        '/algorithm': {
          target: env.LUMORA_API_TARGET || 'http://127.0.0.1:8888',
          changeOrigin: true,
          timeout: 75000,
          proxyTimeout: 75000,
        },
        '/backend': {
          target: env.LUMORA_API_TARGET || 'http://127.0.0.1:8888',
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/backend/, ''),
        },
      },
    },
  }
})
