// Aura-omni — serveur Node.js (aucune dépendance Python).
// Lance :  npm install   puis   npm start   (page servie ; le modèle tourne dans le navigateur, WebGPU)
//   npm run cpu   → le modèle tourne côté serveur (CPU/DirectML)      npm run mock → test sans modèle
//
// Variables d'environnement (toutes facultatives) :
//   PORT=5000  HOST=127.0.0.1  (HOST=0.0.0.0 pour y accéder depuis un téléphone du même Wi-Fi)
//   MODEL_ID=onnx-community/Qwen3.5-0.8B-ONNX-OPT
//   MODEL_CLASS=Qwen3_5ForConditionalGeneration
//   DTYPE={"embed_tokens":"q4f16","decoder_model_merged":"q4f16","vision_encoder":"fp16"}   (défaut ; une simple chaîne comme q4 est aussi acceptée)
//   DEVICE=cpu        (cpu | dml sous Windows | cuda sous Linux). Si q4f16 échoue sur cpu, essaie DEVICE=dml
//   OFFLINE=1         (n'accède jamais à Internet : utilise seulement ./models)
//   THREADS=0         (nombre de threads CPU ; 0 = automatique)
//   IMG_MAX=448       (taille max des images envoyées au modèle ; plus petit = plus rapide)

import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = path.join(ROOT, 'static');
const UPLOADS_DIR = path.join(ROOT, 'uploads');
const CONV_DIR = path.join(ROOT, 'data', 'conversations');
const MODELS_DIR = path.join(ROOT, 'models');
const NODE_MODULES = path.join(ROOT, 'node_modules');
for (const d of [UPLOADS_DIR, CONV_DIR, MODELS_DIR]) fs.mkdirSync(d, { recursive: true });

const PORT = Number(process.env.PORT) || 5000;
const HOST = process.env.HOST || '127.0.0.1';
const MOCK = process.argv.includes('--mock');
const STATIC_ONLY = process.argv.includes('--static'); // le modèle tourne dans le navigateur (WebGPU)
const MODEL_ID = process.env.MODEL_ID || 'onnx-community/Qwen3.5-0.8B-ONNX-OPT';
const MODEL_CLASS = process.env.MODEL_CLASS || 'Qwen3_5ForConditionalGeneration';
const DEVICE = process.env.DEVICE || 'cpu';
const DTYPE = (() => {
  const v = process.env.DTYPE;
  if (!v) return { embed_tokens: 'q4f16', decoder_model_merged: 'q4f16', vision_encoder: 'fp16' };
  return v.trim().startsWith('{') ? JSON.parse(v) : v;
})();
const THREADS = Number(process.env.THREADS) || 0;      // 0 = laisser onnxruntime choisir
const IMG_MAX = Number(process.env.IMG_MAX) || 448;    // côté max des images envoyées au modèle (px)
const VISION = /ConditionalGeneration/.test(MODEL_CLASS);
const MAX_HISTORY = 12;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ───────────────────────── Moteurs ─────────────────────────

async function createOnnxEngine() {
  const tjs = await import('@huggingface/transformers');
  tjs.env.cacheDir = MODELS_DIR;
  if (process.env.OFFLINE === '1') tjs.env.allowRemoteModels = false;

  let lastPct = -10;
  const files = {};
  const onProgress = (e) => {
    if (e.status !== 'progress' || !e.file) return;
    files[e.file] = { l: e.loaded || 0, t: e.total || 0 };
    let l = 0, t = 0;
    for (const k in files) { l += files[k].l; t += files[k].t; }
    const pct = t ? Math.floor((100 * l) / t) : 0;
    if (pct >= lastPct + 10) { lastPct = pct; console.log(`  téléchargement du modèle… ${pct} %`); }
  };

  console.log(`Chargement du modèle ${MODEL_ID} (${MODEL_CLASS}, dtype=${JSON.stringify(DTYPE)}, device=${DEVICE})…`);
  const Model = tjs[MODEL_CLASS];
  if (!Model) {
    let ver = '?';
    try { ver = JSON.parse(fs.readFileSync(path.join(NODE_MODULES, '@huggingface', 'transformers', 'package.json'), 'utf8')).version; } catch {}
    const dispo = Object.keys(tjs).filter((k) => /qwen3/i.test(k)).join(', ') || 'aucune';
    throw new Error(`Classe ${MODEL_CLASS} introuvable (transformers installé : ${ver}). Classes Qwen3 disponibles : ${dispo}`);
  }
  // Les classes « ConditionalGeneration » passent par le processeur (chemin de la démo officielle Qwen3.5).
  const processor = /ConditionalGeneration/.test(MODEL_CLASS)
    ? await tjs.AutoProcessor.from_pretrained(MODEL_ID, { progress_callback: onProgress })
    : null;
  const tokenizer = processor ? processor.tokenizer : await tjs.AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: onProgress });
  const opts = { device: DEVICE, dtype: DTYPE, progress_callback: onProgress };
  if (THREADS) opts.session_options = { intraOpNumThreads: THREADS };
  const model = await Model.from_pretrained(MODEL_ID, opts);

  return {
    name: MODEL_ID,
    vision: !!processor,
    makeStopper: () => new tjs.InterruptableStoppingCriteria(),
    async generate({ messages, images = [], think, stopper, onChunk }) {
      let inputs;
      if (processor) {
        // Images : fichiers de uploads/ → RawImage, réduites pour limiter le nombre de tokens visuels.
        const raws = [];
        for (const file of images) {
          let img = await tjs.RawImage.fromBlob(new Blob([await fsp.readFile(file)]));
          const k = Math.min(1, IMG_MAX / Math.max(img.width, img.height));
          if (k < 1) img = await img.resize(Math.max(28, Math.round(img.width * k)), Math.max(28, Math.round(img.height * k)));
          raws.push(img);
        }
        const msgs = messages.map((m, i) => {
          const parts = [];
          if (raws.length && i === messages.length - 1) for (let n = 0; n < raws.length; n++) parts.push({ type: 'image' });
          parts.push({ type: 'text', text: m.content });
          return { role: m.role, content: parts };
        });
        const prompt = processor.apply_chat_template(msgs, {
          add_generation_prompt: true,
          tokenizer_kwargs: { enable_thinking: !!think },
        });
        inputs = raws.length ? await processor(prompt, raws) : await processor(prompt);
      } else {
        inputs = tokenizer.apply_chat_template(messages, {
          add_generation_prompt: true,
          return_dict: true,
          enable_thinking: !!think,
        });
      }
      let nTok = 0, t0 = 0;
      const streamer = new tjs.TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: onChunk,
        token_callback_function: () => { if (!t0) t0 = performance.now(); nTok++; },
      });
      const tStart = performance.now();
      await model.generate({
        ...inputs,
        max_new_tokens: think ? 2048 : 1024,
        do_sample: true,
        temperature: think ? 0.6 : 0.7,
        top_p: think ? 0.95 : 0.8,
        top_k: 20,
        streamer,
        stopping_criteria: stopper,
      });
      // Vitesse affichée dans le terminal : sert à comparer les réglages (DTYPE, DEVICE, MODEL_ID…).
      const tEnd = performance.now();
      const tps = nTok > 1 && t0 ? (nTok - 1) / ((tEnd - t0) / 1000) : 0;
      console.log(`  ${nTok} tokens · 1er token après ${t0 ? ((t0 - tStart) / 1000).toFixed(1) : '?'} s · ${tps.toFixed(2)} tok/s`);
    },
  };
}

// Faux moteur pour vérifier que l'interface et le serveur communiquent bien.
function createMockEngine() {
  return {
    name: 'mock',
    makeStopper: () => ({ interrupted: false, interrupt() { this.interrupted = true; } }),
    async generate({ messages, think, stopper, onChunk }) {
      const last = messages[messages.length - 1].content;
      if (think) { onChunk('Je réfléchis à la question… '); await sleep(60); onChunk('</think>\n\n'); }
      const text = `Mode test : tu as écrit « ${last} ». **Le serveur Node fonctionne.** Formule : $E = mc^2$.`;
      for (const w of text.split(/(?<= )/)) {
        if (stopper.interrupted) break;
        onChunk(w);
        await sleep(25);
      }
    },
  };
}

let engine = null, engineError = null;
const enginePromise = (STATIC_ONLY ? Promise.reject(new Error('Serveur en mode --static : le modèle tourne dans le navigateur (WebGPU).')) : MOCK ? Promise.resolve(createMockEngine()) : createOnnxEngine())
  .then((e) => { engine = e; console.log(`Modèle prêt : ${e.name}`); })
  .catch((err) => { engineError = err; if (!STATIC_ONLY) console.error('Erreur au chargement du modèle :', err); });

// Sépare le flux en « réflexion » (jusqu'à </think>) et « réponse ».
// Avec enable_thinking, le gabarit de Qwen3.5 ouvre déjà <think> dans le prompt.
function makeThinkSplitter(startInThink, onThink, onContent) {
  const OPEN = '<think>', CLOSE = '</think>';
  let mode = startInThink ? 'think' : 'content';
  let buf = '', started = false;
  function holdLen(s, tag) {
    const max = Math.min(s.length, tag.length - 1);
    for (let k = max; k > 0; k--) if (tag.startsWith(s.slice(s.length - k))) return k;
    return 0;
  }
  function pump(final) {
    for (;;) {
      if (mode === 'think') {
        if (!started) {
          const t = buf.replace(/^\s+/, '');
          if (!final && t.length < OPEN.length && OPEN.startsWith(t)) return;
          if (t.startsWith(OPEN)) buf = t.slice(OPEN.length).replace(/^\n/, '');
          started = true;
        }
        const i = buf.indexOf(CLOSE);
        if (i >= 0) {
          if (i > 0) onThink(buf.slice(0, i));
          buf = buf.slice(i + CLOSE.length).replace(/^\s+/, '');
          mode = 'content';
          continue;
        }
        const keep = final ? 0 : holdLen(buf, CLOSE);
        if (buf.length > keep) { onThink(buf.slice(0, buf.length - keep)); buf = buf.slice(buf.length - keep); }
        return;
      }
      if (buf) { onContent(buf); buf = ''; }
      return;
    }
  }
  return { feed(c) { buf += c; pump(false); }, flush() { pump(true); } };
}

// ───────────────────────── Conversations (fichiers JSON) ─────────────────────────

const ID_RE = /^[\w-]+$/;
const convPath = (id) => path.join(CONV_DIR, id + '.json');

async function readConv(id) {
  if (!ID_RE.test(id)) return null;
  try { return JSON.parse(await fsp.readFile(convPath(id), 'utf8')); } catch { return null; }
}
async function writeConv(conv) { await fsp.writeFile(convPath(conv.id), JSON.stringify(conv), 'utf8'); }
async function listConvs() {
  const out = [];
  for (const f of await fsp.readdir(CONV_DIR)) {
    if (!f.endsWith('.json')) continue;
    try {
      const c = JSON.parse(await fsp.readFile(path.join(CONV_DIR, f), 'utf8'));
      out.push({ id: c.id, title: c.title, updated: c.updated || 0 });
    } catch {}
  }
  out.sort((a, b) => b.updated - a.updated);
  return out.map(({ id, title }) => ({ id, title }));
}

// ───────────────────────── Utilitaires HTTP ─────────────────────────

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.webp': 'image/webp', '.gif': 'image/gif', '.svg': 'image/svg+xml', '.ico': 'image/x-icon',
  '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf',
};

function json(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Content-Length': Buffer.byteLength(body) });
  res.end(body);
}

function safeJoin(base, rel) {
  const p = path.resolve(base, '.' + path.sep + rel);
  return p === base || p.startsWith(base + path.sep) ? p : null;
}

async function sendFile(res, filePath) {
  try {
    const st = await fsp.stat(filePath);
    if (!st.isFile()) throw new Error('not a file');
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
      'Content-Length': st.size,
      'Cache-Control': 'no-cache',
    });
    fs.createReadStream(filePath).pipe(res);
  } catch {
    json(res, 404, { error: 'introuvable' });
  }
}

function readJson(req, limit = 40 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) { reject(new Error('Requête trop volumineuse')); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')); }
      catch { reject(new Error('JSON invalide')); }
    });
    req.on('error', reject);
  });
}

// /vendor/* : d'abord static/vendor/, sinon les paquets npm (katex, marked, dompurify).
const VENDOR_FALLBACK = {
  'katex.min.css': 'katex/dist/katex.min.css',
  'katex.min.js': 'katex/dist/katex.min.js',
  'auto-render.min.js': 'katex/dist/contrib/auto-render.min.js',
  'marked.min.js': 'marked/marked.min.js',
  'purify.min.js': 'dompurify/dist/purify.min.js',
};
async function sendVendor(res, rel) {
  const own = safeJoin(path.join(STATIC_DIR, 'vendor'), rel);
  if (own && fs.existsSync(own)) return sendFile(res, own);
  if (VENDOR_FALLBACK[rel]) return sendFile(res, path.join(NODE_MODULES, VENDOR_FALLBACK[rel]));
  if (rel.startsWith('fonts/')) {
    const f = safeJoin(path.join(NODE_MODULES, 'katex', 'dist', 'fonts'), rel.slice('fonts/'.length));
    if (f) return sendFile(res, f);
  }
  return json(res, 404, { error: 'introuvable' });
}

// ───────────────────────── Génération (/stream) ─────────────────────────

let active = null; // { stopper, res } : une seule génération à la fois

function systemPrompt(userName) {
  return "Tu es Aura, un assistant IA qui tourne localement sur l'ordinateur de l'utilisateur. "
    + "Réponds de façon claire et utile, en français sauf si l'utilisateur écrit dans une autre langue. "
    + 'Utilise le Markdown, et LaTeX avec $...$ pour les formules.'
    + (userName ? " Le prénom de l'utilisateur est " + userName + '.' : '');
}

async function saveImages(list) {
  const names = [];
  for (const src of (Array.isArray(list) ? list : []).slice(0, 6)) {
    const m = /^data:image\/(png|jpe?g|webp|gif);base64,(.+)$/s.exec(String(src));
    if (!m) continue;
    const name = randomUUID() + '.' + (m[1] === 'jpeg' ? 'jpg' : m[1]);
    await fsp.writeFile(path.join(UPLOADS_DIR, name), Buffer.from(m[2], 'base64'));
    names.push(name);
  }
  return names;
}

async function handleStream(req, res) {
  let body;
  try { body = await readJson(req); } catch (e) { return json(res, 400, { error: String(e.message) }); }

  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    Connection: 'keep-alive',
    'X-Accel-Buffering': 'no',
  });
  const send = (o) => { if (!res.writableEnded) res.write('data: ' + JSON.stringify(o) + '\n\n'); };
  const fail = (message) => { send({ type: 'error', message }); send({ type: 'done' }); res.end(); };

  if (active) return fail('Une génération est déjà en cours.');
  const message = String(body.message || '').trim();
  if (!message && !(body.images && body.images.length)) return fail('Message vide.');

  await enginePromise;
  if (engineError) return fail('Le modèle n\'a pas pu démarrer : ' + (engineError.message || engineError));

  let finished = false;
  const stopper = engine.makeStopper();
  active = { stopper, res };
  res.on('close', () => { if (!finished) { try { stopper.interrupt(); } catch {} } });

  try {
    let conv = body.conversation_id ? await readConv(String(body.conversation_id)) : null;
    if (!conv) conv = { id: randomUUID(), title: (message || 'Image').slice(0, 48), messages: [], updated: Date.now() };
    send({ type: 'meta', conversation_id: conv.id });

    const images = await saveImages(body.images);
    const userText = message || '(image)';
    const messages = [{ role: 'system', content: systemPrompt(body.user_name ? String(body.user_name).slice(0, 30) : '') }];
    for (const m of conv.messages.slice(-MAX_HISTORY)) messages.push({ role: m.role, content: m.content });
    messages.push({ role: 'user', content: userText });

    let answer = '';
    const split = makeThinkSplitter(
      !!body.think,
      (t) => send({ type: 'think', token: t }),
      (t) => { answer += t; send({ type: 'content', token: t }); }
    );
    const imagePaths = images.map((n) => path.join(UPLOADS_DIR, n));
    await engine.generate({ messages, images: imagePaths, think: !!body.think, stopper, onChunk: (c) => split.feed(c) });
    split.flush();

    conv.messages.push({ role: 'user', content: userText, images });
    if (answer.trim()) conv.messages.push({ role: 'assistant', content: answer.trim() });
    conv.updated = Date.now();
    await writeConv(conv);
    send({ type: 'done' });
  } catch (err) {
    console.error(err);
    send({ type: 'error', message: String((err && err.message) || err) });
  } finally {
    finished = true;
    active = null;
    if (!res.writableEnded) res.end();
  }
}

// ───────────────────────── Routes ─────────────────────────

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    let p;
    try { p = decodeURIComponent(url.pathname); } catch { return json(res, 400, { error: 'URL invalide' }); }
    const m = req.method;

    if (m === 'POST' && p === '/stream') return await handleStream(req, res);
    if (m === 'POST' && p === '/stop') {
      if (active) { try { active.stopper.interrupt(); } catch {} }
      return json(res, 200, { ok: true });
    }
    if (m === 'GET' && p === '/capabilities') return json(res, 200, { vision: VISION });
    if (m === 'GET' && p === '/conversations') return json(res, 200, { conversations: await listConvs() });

    const cm = p.match(/^\/conversations\/([\w-]+)$/);
    if (cm) {
      if (m === 'GET') {
        const c = await readConv(cm[1]);
        return c ? json(res, 200, c) : json(res, 404, { error: 'introuvable' });
      }
      if (m === 'DELETE') {
        try { await fsp.unlink(convPath(cm[1])); } catch {}
        return json(res, 200, { ok: true });
      }
    }

    if (m === 'GET' && p.startsWith('/uploads/')) {
      const f = safeJoin(UPLOADS_DIR, p.slice('/uploads/'.length));
      return f ? await sendFile(res, f) : json(res, 404, { error: 'introuvable' });
    }
    // /models/* : le dossier models/ (cache ONNX) servi tel quel, pour que le navigateur charge le modèle local.
    if (m === 'GET' && p.startsWith('/models/')) {
      const f = safeJoin(MODELS_DIR, p.slice('/models/'.length));
      return f ? await sendFile(res, f) : json(res, 404, { error: 'introuvable' });
    }
    if (m === 'GET' && p.startsWith('/vendor/')) return await sendVendor(res, p.slice('/vendor/'.length));
    if (m === 'GET') {
      const f = safeJoin(STATIC_DIR, p === '/' ? 'index.html' : p.slice(1));
      return f ? await sendFile(res, f) : json(res, 404, { error: 'introuvable' });
    }
    json(res, 404, { error: 'introuvable' });
  } catch (err) {
    console.error(err);
    if (!res.headersSent) json(res, 500, { error: 'erreur serveur' });
    else res.end();
  }
});

process.on('unhandledRejection', (e) => console.error('unhandledRejection:', e));
server.listen(PORT, HOST, () => {
  console.log(`Aura-omni : http://${HOST === '0.0.0.0' ? 'localhost' : HOST}:${PORT}${MOCK ? '  (mode test, sans modèle)' : STATIC_ONLY ? '  (modèle dans le navigateur, WebGPU)' : ''}`);
  if (STATIC_ONLY) console.log('Ouvre cette adresse dans Chrome ou Edge. Le 1er message télécharge le modèle (~0,7 Go), puis il reste en cache.');
});
