// Copie KaTeX, marked et DOMPurify depuis node_modules vers static/vendor/
// (nécessaire pour publier static/ tel quel sur GitHub Pages). Usage : npm run vendor
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const NM = path.join(ROOT, 'node_modules');
const OUT = path.join(ROOT, 'static', 'vendor');
const FILES = {
  'katex.min.css': 'katex/dist/katex.min.css',
  'katex.min.js': 'katex/dist/katex.min.js',
  'auto-render.min.js': 'katex/dist/contrib/auto-render.min.js',
  'marked.min.js': 'marked/marked.min.js',
  'purify.min.js': 'dompurify/dist/purify.min.js',
};
fs.mkdirSync(OUT, { recursive: true });
let ok = true;
for (const [dest, src] of Object.entries(FILES)) {
  const from = path.join(NM, src);
  if (!fs.existsSync(from)) { console.error('manquant :', src, '(fais d\'abord npm install)'); ok = false; continue; }
  fs.copyFileSync(from, path.join(OUT, dest));
  console.log('copié :', dest);
}
const fonts = path.join(NM, 'katex', 'dist', 'fonts');
if (fs.existsSync(fonts)) { fs.cpSync(fonts, path.join(OUT, 'fonts'), { recursive: true }); console.log('copié : fonts/'); }
else { console.error('manquant : katex/dist/fonts'); ok = false; }
process.exit(ok ? 0 : 1);
