import fs from 'node:fs';
import path from 'node:path';

const DIST_DIR = path.resolve(import.meta.dir, 'dist');
const PORT = Number(process.env.PORT || 4173);

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.wasm': 'application/wasm',
};

const server = Bun.serve({
  hostname: '127.0.0.1',
  port: PORT,
  fetch(req) {
    const url = new URL(req.url);
    let pathname = decodeURIComponent(url.pathname);
    if (pathname.endsWith('/')) pathname += 'index.html';
    let filePath = path.join(DIST_DIR, pathname);
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      const idx = path.join(filePath, 'index.html');
      if (fs.existsSync(idx)) filePath = idx;
      else filePath = path.join(DIST_DIR, '404.html');
    }
    const ext = path.extname(filePath).toLowerCase();
    const status = filePath.endsWith('404.html') && !pathname.endsWith('404.html') ? 404 : 200;
    return new Response(Bun.file(filePath), {
      status,
      headers: {
        'Content-Type': MIME[ext] || 'application/octet-stream',
        'Cache-Control': 'no-cache',
      },
    });
  },
});

console.log(`NInfer Workstation docs preview serving ${DIST_DIR} at http://127.0.0.1:${server.port}/`);
