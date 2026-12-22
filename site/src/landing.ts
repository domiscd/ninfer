import { ALL_DOCS, DEMO_FILES, DOC_GROUPS } from './nav';
import { escapeAttr, renderFooter, renderHeader, renderSearchModal, renderSocialMeta, THEME_BOOTSTRAP_INLINE } from './docs-layout';
import { getSharedHighlighter, renderCodeWell } from './markdown';
import { benchmarks, capacity, devices } from './landing-models';

const icon = (paths: string) => `<svg class="glyph" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${paths}"/></svg>`;
const arrow = icon('M4 12h16m-6-6 6 6-6 6');
const windows = '<svg class="glyph" aria-hidden="true" viewBox="0 0 18 18" fill="currentColor"><path d="M1 1h7.4v7.4H1zm8.6 0H17v7.4H9.6zM1 9.6h7.4V17H1zm8.6 0H17V17H9.6z"/></svg>';

// The static diagram stays visible on devices without a 3D renderer.
const fallback = `<svg class="plinth-fallback" viewBox="0 -22 780 370" aria-hidden="true">
  <defs>
    <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <path d="M0 0v8" stroke="var(--s-accent)" stroke-width="3"/>
    </pattern>
    <pattern id="blocks" width="22" height="30" patternUnits="userSpaceOnUse">
      <rect x="1" y="1" width="18" height="26" rx="2" fill="var(--s-gen)"/>
    </pattern>
    <g id="board" transform="matrix(1 .31 -.78 .42 214 28)">
      <rect width="540" height="230" rx="10" fill="var(--s-soft)" stroke="var(--s-gray-2)" stroke-width="2"/>
    </g>
  </defs>
  <use href="#board" y="14"/><use href="#board" y="7"/><use href="#board"/>
  <g transform="matrix(1 .31 -.78 .42 214 8)" stroke-width="2">
    ${[0, 12, 24, 36].map(y => `<rect x="22" y="22" width="188" height="184" rx="6" fill="var(--s-soft)" stroke="var(--s-gray)" transform="translate(${-y * .78} ${-y})"/>`).join('')}
    <text x="65" y="100" fill="var(--s-ink)" font-size="84" font-weight="700">n<tspan fill="var(--s-accent)">.</tspan></text>
    <text id="fallback-capacity" x="108" y="138" text-anchor="middle" fill="var(--s-ink)" font-size="28" font-weight="600">${devices[0].capacity}</text>
    <rect x="242" y="29" width="154" height="60" fill="var(--s-read)"/>
    <rect x="242" y="90" width="154" height="120" fill="url(#blocks)"/>
    <rect x="434" y="24" width="84" height="182" fill="url(#hatch)" stroke="var(--s-accent)"/>
  </g>
</svg>`;

const protocols = [
  {
    id: 'chat', tab: 'OpenAI Chat', title: 'Stream a chat response', route: 'chat/completions',
    desc: 'Receive tokens as they arrive. Chat Completions also supports tool calls, token log probabilities and JSON Schema constraints.',
    anchor: 'openai-chat-completions',
    body: {
      stream: true,
      messages: [{ role: 'user', content: 'Explain the KV cache in two sentences.' }],
    },
  },
  {
    id: 'messages', tab: 'Anthropic Messages', title: 'Continue a conversation', route: 'messages',
    desc: 'Pass conversation history, images and tool results through the Messages API. Reuse cached prefixes across turns.',
    anchor: 'anthropic-messages',
    body: {
      max_tokens: 128,
      messages: [{ role: 'user', content: 'When can a model reuse a prompt prefix?' }],
    },
  },
  {
    id: 'systemone', tab: 'System One', title: 'Route a support ticket', route: 'systemone',
    desc: 'Define choices and their criteria. System One reads the model’s scores to select a department without generating a written reply.',
    anchor: 'typesafe-system-one',
    body: {
      state: 'I was charged twice for one order.',
      questions: { department: {
        type: 'choice', instructions: 'Who should handle this ticket?',
        criteria: { billing: 'Charges and refunds', shipping: 'Delivery', general: null },
      } },
    },
  },
  {
    id: 'rerank', tab: 'Rerank', title: 'Rank documents by relevance', route: 'rerank',
    desc: 'Send a query and candidate passages to the Jina-compatible endpoint. The loaded model scores each passage in turn.',
    anchor: 'document-reranking-post-v1rerank',
    body: {
      query: 'Where is my invoice?',
      documents: ['Open Billing to download a PDF.', 'Your order ships tomorrow.'],
      top_n: 1, return_documents: true,
    },
  },
  {
    id: 'score', tab: 'Causal scoring', title: 'Score candidate answers', route: 'score',
    desc: 'Ask independent questions about a shared document. For single-token choices, inspect both the candidate probabilities and the mass outside the list.',
    anchor: 'closed-set-scoring-post-v1score',
    body: {
      messages: [{ role: 'system', content: 'The invoice was paid on Monday.' }],
      questions: [{ id: 'paid', content: 'Is it paid? A for yes, B for no.', candidates: ['A', 'B'] }],
      chat_template_kwargs: { enable_thinking: false },
    },
  },
];

// The same Qwen4Exp model handles all three requests. Only Chat takes an
// overlay suffix here; keep the other two payloads on the unqualified id.
const concurrent = `const ticket = "I was billed twice. Can I get a refund?";
const [chat, ranking, decision] = await Promise.all([
  post("chat/completions", {
    model: "default:stock",
    messages: [{ role: "user", content: ticket }]
  }),
  post("rerank", {
    query: ticket, documents: ["Refund policy", "Shipping dates"]
  }),
  post("systemone", {
    state: ticket,
    questions: { refund: { type: "noul", instructions: "Refund requested?" } }
  })
]);
console.log(chat, ranking, decision);

async function post(path, body) {
  const res = await fetch("http://127.0.0.1:8080/v1/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: "default", ...body })
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}`;

function renderSharedModel(basePath: string) {
  return `<div class="shared-model">
    <div class="shared-base">
      <svg class="weight-stack" viewBox="0 0 120 108" aria-hidden="true">
        <defs>
          <g id="plate">
            <path d="M6 30v8l54 25 54-25v-8" fill="var(--s-soft)" stroke="currentColor"/>
            <path d="M6 30 60 5l54 25-54 25Z" fill="var(--s-surface)" stroke="currentColor"/>
          </g>
        </defs>
        <use href="#plate" y="42"/><use href="#plate" y="32"/><use href="#plate" y="22"/>
        <path class="overlay-layer style-layer" d="M6 30 60 5l54 25-54 25Z" transform="translate(0 11)"/>
        <path class="overlay-layer kb-layer" d="M6 30 60 5l54 25-54 25Z"/>
      </svg>
      <div><strong>Qwen4-35B-A3B</strong><span>Shared base weights</span></div>
    </div>
    <svg class="connections" viewBox="0 0 100 210" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 105H24C65 105 38 35 76 35H100M0 105H100M0 105H24C65 105 38 175 76 175H100"/>
    </svg>
    <div class="routes">
      <div class="route chat-route">
        <strong>Chat</strong><code>/v1/chat/completions</code>
        <fieldset class="segmented overlay-picker">
          <legend class="sr-only">Chat overlay example</legend>
          <label><input type="radio" name="overlay" value="stock" checked><span>Stock</span></label>
          <label><input type="radio" name="overlay" value="style@0.85"><span>Style</span></label>
          <label><input type="radio" name="overlay" value="style@0.85+kb"><span>Style + KB</span></label>
        </fieldset>
      </div>
      <div class="route"><strong>Rerank</strong><code>/v1/rerank</code><span>Base weights</span></div>
      <div class="route"><strong>System One</strong><code>/v1/systemone</code><span>Base weights</span></div>
    </div>
  </div>
  <div class="overlay-note">
    <p>Try a <a href="${basePath}docs/serving/#runtime-overlays">runtime overlay</a> on the Qwen4Exp chat request below. Only its model name changes. Rerank and System One keep using the base weights.</p>
    <div aria-live="polite">
      <code id="chat-alias">default:stock</code>
      <span id="overlay-detail">Stock bypasses any default overlay for this chat.</span>
    </div>
  </div>`;
}

function renderPlinth(basePath: string) {
  const { presets } = devices[0];
  const initial = presets[0];
  const labels = [
    ['weights', 'Model weights', initial.weights],
    ['cache', 'Paged KV cache', initial.cache],
    ['reserve', 'Desktop reserve', initial.reserve],
  ];
  return `<section class="plinth-stage" aria-label="Blackwell GPU memory schematic">
    <div class="plinth-controls">
      <fieldset class="segmented device-picker">
        <legend class="sr-only">GPU for memory showcase</legend>
        ${devices.map((d, i) => `<label><input type="radio" name="device" value="${i}" ${i ? '' : 'checked'}><span>${d.gpu} <small>${d.capacity}</small></span></label>`).join('')}
      </fieldset>
      <div class="model-tabs" role="tablist" aria-label="Model presets">
        ${presets.map((p, i) => `<button type="button" id="model-${i}" role="tab" class="model-tab" aria-selected="${i === 0}" aria-controls="model-panel" aria-keyshortcuts="${i + 1}" tabindex="${i === 0 ? 0 : -1}"><kbd aria-hidden="true">${i + 1}</kbd><span>${p.tab}</span></button>`).join('')}
      </div>
    </div>
    <div id="model-panel" role="tabpanel" aria-labelledby="model-0">
      <div class="plinth-canvas-wrap" id="plinth-canvas-wrap">
        <canvas class="plinth-canvas" id="plinth-canvas" aria-label="Illustration of model weights, paged context and desktop reserve. Block sizes and activity are illustrative."></canvas>
        ${fallback}
        <svg class="plinth-leaders" id="plinth-leaders" aria-hidden="true">
          ${labels.map(([part]) => `<g class="leader-${part}"><polyline/><circle r="4"/></g>`).join('')}
        </svg>
        ${labels.map(([part, title, sub]) => `<div class="plinth-label plinth-label-${part}">
          <strong>${title}</strong><span id="label-${part}">${sub}</span>
        </div>`).join('')}
      </div>
      <div class="scene-tools">
        <div class="scene-caption">
          <span>VRAM illustration</span>
          <span id="plinth-config">${initial.mode} · ${initial.context}</span>
          <span id="plinth-inspect" class="interactive-only">Drag to rotate</span>
        </div>
        <div class="scene-actions interactive-only">
          <button id="plinth-layers" type="button" aria-pressed="false" title="Separate the memory layers">
            ${icon('m2 7 10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5')}<span>Explode</span>
          </button>
          <button id="plinth-hold" type="button" aria-pressed="false" title="Pause the animation">
            ${icon('M8 5v14m8-14v14')}${icon('M6 4v16l13-8Z')}<span>Pause</span>
          </button>
        </div>
      </div>
      <div class="proof-rail">
        <dl class="rail-items" aria-live="polite" aria-atomic="true">
          ${initial.metrics.map(([label, value, series]) => `<div><dt class="${series || ''}">${label}</dt><dd>${value}</dd></div>`).join('')}
        </dl>
        <a class="report-link" id="proof-rail-source" href="${basePath}docs/${initial.report}">View benchmark ${arrow}</a>
      </div>
    </div>
  </section>`;
}

function renderBenchmarks(basePath: string) {
  return `<section class="landing-section" id="models" aria-labelledby="models-heading">
    <div class="section-head">
      <h2 id="models-heading">Blackwell benchmarks</h2>
      <p>These runs use different prompts, context sizes and settings. Open a report to see how each result was measured.</p>
    </div>
    <fieldset class="segmented gpu-filter">
      <legend class="sr-only">Filter benchmarks by GPU</legend>
      ${['All GPUs', ...devices.map(d => d.gpu)].map((gpu, i) =>
        `<label><input type="radio" name="gpu" value="${i ? gpu : ''}" ${i ? '' : 'checked'}><span>${gpu}</span></label>`).join('')}
    </fieldset>
    <table class="spec-table" aria-labelledby="models-heading">
      <thead><tr><th scope="col">Model</th><th scope="col">Hardware</th><th scope="col">Configuration</th><th scope="col">Measured result</th><th scope="col"><span class="sr-only">Source</span></th></tr></thead>
      <tbody>${benchmarks.map(b => `<tr data-gpu="${b.gpu}">
        <th scope="row">${b.name}</th>
        <td>${b.gpu}<small>${capacity[b.gpu]}${b.platform ? ` · ${b.platform}` : ''}</small></td>
        <td>${b.mode}<small>${b.format}</small></td>
        <td><strong>${b.result}</strong><small>${b.workload}</small></td>
        <td><a class="report-link" href="${basePath}docs/${b.report}" aria-label="View ${b.name} benchmark on ${b.gpu}">Report ${arrow}</a></td>
      </tr>`).join('')}</tbody>
    </table>
    <p class="spec-footnote">All runs use v3 <span class="mono">.ninfer</span> artifacts on <span class="mono">sm_120a</span>. In the <a href="${basePath}docs/windows-app/">Windows app</a>, you can reserve VRAM for the desktop and unload idle models.</p>
  </section>`;
}

function renderArcade(basePath: string) {
  const dice = icon('M6 3h12a3 3 0 0 1 3 3v12a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V6a3 3 0 0 1 3-3Z M7.5 7.5h.3m8.4 0h.3M12 12h.3m-4.8 4.5h.3m8.4 0h.3');
  const play = `<svg class="glyph" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M3 1h2v1h2v2h2v1h2v2h2v2h-2v2H9v1H7v2H5v1H3Z"/></svg>`;
  const demos = DEMO_FILES.map(d => `<li>
    <a class="demo-link"${d.game ? ' data-game' : ''} href="${basePath}demos/${d.file}">
      <span class="demo-preview">
        <img alt="" width="800" height="500" loading="lazy" decoding="async" src="${basePath}assets/arcade/${d.file.replace('.html', '.webp')}">
      </span>
      <strong>${escapeAttr(d.name)}${d.game ? play : arrow}</strong>
      <span class="demo-description">${escapeAttr(d.desc)}</span>
    </a>
  </li>`).join('');

  return `<section class="landing-section" id="demos" aria-labelledby="demos-heading">
    <div class="section-head">
      <div>
        <h2 id="demos-heading">Decision arcade</h2>
        <p>Play a round yourself or <a href="${basePath}docs/decision-arcade/">connect your model</a> and watch it choose each move.</p>
      </div>
      <button type="button" class="btn-primary" id="random-game" hidden>${dice} Random game</button>
    </div>
    <ul class="demo-grid">${demos}</ul>
  </section>`;
}

export async function renderLandingPage(basePath: string): Promise<string> {
  const highlighter = await getSharedHighlighter();
  const samples = [
    {
      id: 'concurrent', tab: 'All three', title: 'Send three requests together',
      desc: 'Start a Qwen4Exp server on port 8080. Run this JavaScript in a Node.js module to draft a reply, rank help articles and detect a refund request in parallel.',
      anchor: 'execution-behavior', code: concurrent, lang: 'javascript',
    },
    ...protocols.map(p => {
      const body = JSON.stringify({ model: p.id === 'chat' ? 'default:stock' : 'default', ...p.body }, null, 2);
      const code = `curl http://127.0.0.1:8080/v1/${p.route} \\\n  -H "Content-Type: application/json" \\\n  -d '${body}'`;
      return { ...p, code, lang: 'bash' };
    }),
  ];
  const tabs = samples.map((p, i) => `<button type="button" class="protocol-tab" role="tab" id="tab-${p.id}" aria-controls="proto-${p.id}" aria-selected="${!i}" tabindex="${i ? -1 : 0}">${p.tab}</button>`).join('');
  const panels = samples.map((p, i) => {
    const snippet = renderCodeWell(highlighter, p.code, p.lang)
      .replace('default:stock', '<span data-chat-model>default:stock</span>');
    return `<div class="protocol-panel" id="proto-${p.id}" role="tabpanel" aria-labelledby="tab-${p.id}"${i ? ' hidden' : ''}>
      <div class="protocol-copy">
        <h3>${p.title}</h3>
        ${'route' in p ? `<code class="endpoint">POST /v1/${p.route}</code>` : ''}
        <p>${p.desc}</p>
        <a class="link-quiet" href="${basePath}docs/serving/#${p.anchor}">${i ? 'API reference' : 'How concurrency works'} ${arrow}</a>
      </div>
      ${snippet}
    </div>`;
  }).join('');

  const maintainer = {
    title: 'Maintainer reference',
    items: ['engine-architecture', 'artifact-container', 'paged-kv-cache', 'dflash', 'op-development', 'upstream-ports']
      .map(slug => ALL_DOCS.find(i => i.route === `docs/maintainer/${slug}/`)!),
  };
  const directory = [...DOC_GROUPS.slice(0, 3), maintainer].map(g => `<div class="docs-dir-col">
    <h3>${escapeAttr(g.title)}</h3>
    <ul>${g.items.slice(0, 6).map(i => `<li><a href="${basePath}${i.route}">${escapeAttr(i.title)}</a></li>`).join('')}</ul>
  </div>`).join('');

  return `<!doctype html>
<html lang="en" data-base="${escapeAttr(basePath)}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NInfer Workstation · Single-GPU Blackwell Inference</title>
  <meta name="description" content="Native Windows 11 and Linux C++/CUDA inference engine for RTX 5090 and RTX PRO 6000 Blackwell with visible memory accounting, Supervisor dashboard, and local APIs." />
  ${renderSocialMeta({
    basePath,
    routePath: '',
    title: 'NInfer Workstation · Single-GPU Blackwell Inference',
    description: 'Native Windows 11 and Linux C++/CUDA inference engine for RTX 5090 and RTX PRO 6000 Blackwell with visible memory accounting, Supervisor dashboard, and local APIs.',
  })}
  ${THEME_BOOTSTRAP_INLINE}
  <link rel="stylesheet" href="${basePath}assets/tokens.css" />
  <link rel="stylesheet" href="${basePath}assets/landing.css" />
</head>
<body class="landing">
  ${renderHeader(basePath, 'home', true)}
  <div class="mobile-nav-backdrop" id="mobile-nav-backdrop"></div>
  <nav class="mobile-nav-drawer" id="mobile-nav-drawer" aria-label="Mobile navigation">
    <a href="${basePath}" aria-current="page">Overview</a>
    <a href="#apis">APIs</a>
    <a href="#models">Models</a>
    <a href="#demos">Arcade</a>
    <a href="${basePath}docs/">Docs</a>
    <a href="https://github.com/igorls/ninfer" target="_blank" rel="noopener">GitHub</a>
  </nav>
  <main id="main-content">
    <section class="hero-frame" aria-label="NInfer Workstation overview">
      <div class="hero-copy">
        <h1>Local inference.<br>One Blackwell GPU<span>.</span></h1>
        <div class="hero-cta-col">
          <p>Run chat, rerank and System One at once on the same LLM weights. Apply <a href="#apis">overlays</a> per chat request.</p>
          <div class="hero-actions">
            <a class="btn-primary" href="https://github.com/igorls/ninfer/releases" target="_blank" rel="noopener">${windows} Download for Windows</a>
            <a class="link-quiet" href="${basePath}docs/">Read the docs ${arrow}</a>
          </div>
        </div>
      </div>
      ${renderPlinth(basePath)}
    </section>
    <section class="landing-section" id="apis" aria-labelledby="apis-heading">
      <div class="section-head">
        <h2 id="apis-heading">One model, three jobs at once</h2>
        <p><a href="${basePath}docs/serving/#start-the-server">Start one server</a> on Windows 11 or Linux with <code>--max-concurrency 3</code>. Chat, rerank and System One can run concurrently on the same GPU.</p>
      </div>
      ${renderSharedModel(basePath)}
      <div class="protocol-tabs" role="tablist" aria-label="HTTP API protocols">${tabs}</div>
      ${panels}
    </section>
    ${renderBenchmarks(basePath)}
    ${renderArcade(basePath)}
    <section class="landing-section landing-section-last" id="docs" aria-labelledby="docs-heading">
      <div class="section-head">
        <h2 id="docs-heading">Documentation</h2>
        <a class="link-quiet" href="${basePath}docs/">Browse all guides ${arrow}</a>
      </div>
      <div class="docs-dir-grid">${directory}</div>
    </section>
  </main>
  ${renderFooter(basePath)}
  ${renderSearchModal()}
  <script type="module" src="${basePath}assets/theme.js"></script>
  <script type="module" src="${basePath}assets/landing.js"></script>
</body>
</html>`;
}
