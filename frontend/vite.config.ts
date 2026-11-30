import { defineConfig } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'
// esbuild handles JSX, so no Babel plugin is needed. Single-file output is for hosted previews only.
export default defineConfig({ esbuild: { jsx: 'automatic' }, plugins: process.env.SINGLE ? [viteSingleFile()] : [] })
