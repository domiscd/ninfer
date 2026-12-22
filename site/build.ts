import fs from 'node:fs';
import path from 'node:path';
import { ALL_DOCS, DEMO_FILES, GROUP_BY_SOURCE, SOURCE_TO_ROUTE } from './src/nav';
import { renderMarkdownDoc } from './src/markdown';
import { renderDocPage, escapeAttr, renderHeader, renderFooter, renderSearchModal, renderSocialMeta, THEME_BOOTSTRAP_INLINE } from './src/docs-layout';
import { renderLandingPage } from './src/landing';

const SITE_DIR = path.resolve(import.meta.dir);
const REPO_ROOT = path.resolve(SITE_DIR, '..');
const DIST_DIR = path.join(SITE_DIR, 'dist');

function parseBaseArg(): string {
  const args = process.argv.slice(2);
  let raw = '/';
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === '--base' && args[i + 1]) {
      raw = args[i + 1];
      i += 1;
    } else if (args[i].startsWith('--base=')) {
      raw = args[i].slice('--base='.length);
    }
  }
  if (!raw.startsWith('/')) raw = `/${raw}`;
  if (!raw.endsWith('/')) raw = `${raw}/`;
  return raw;
}

function copyDir(src: string, dest: string): void {
  if (!fs.existsSync(src)) return;
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dest, entry.name);
    if (entry.isDirectory()) copyDir(s, d);
    else fs.copyFileSync(s, d);
  }
}

function ensureDir(dir: string): void {
  fs.mkdirSync(dir, { recursive: true });
}

function rewriteDemoHtmlLinks(html: string, isIndex: boolean, basePath: string): string {
  // Rewrite .md references in copied demo HTML pages to compiled ../docs/<route>/
  let out = html.replace(/href="([^"#]+\.md)(#[^"]*)?"/g, (full, mdTarget: string, hash = '') => {
    const norm = path.posix.normalize(path.posix.join('docs', mdTarget));
    const route = SOURCE_TO_ROUTE.get(norm);
    if (route) return `href="../${route}${hash}"`;
    return full;
  });

  if (isIndex && out.includes('<nav class="switch"')) {
    out = out.replace(
      /(<nav class="switch"[^>]*>\s*)/,
      '$1<a href="../">WORKSTATION</a>\n        ',
    );
  }
  if (isIndex && out.includes('</head>')) {
    const meta = renderSocialMeta({
      basePath,
      routePath: 'demos/',
      title: 'NInfer · Decision Arcade & Demos',
      description: 'Nine live interactive browser demos and logit readouts powered by NInfer Workstation.',
    });
    out = out.replace('</head>', `  ${meta}\n</head>`);
  }
  return out;
}

async function bundleClient(entry: string, outfile: string): Promise<void> {
  const result = await Bun.build({
    entrypoints: [path.join(SITE_DIR, entry)],
    target: 'browser',
    format: 'esm',
    minify: true,
    splitting: false,
    outdir: path.join(DIST_DIR, path.dirname(outfile)),
    naming: path.basename(outfile),
  });
  if (!result.success) {
    console.error(`Bundle failed for ${entry}:`, result.logs);
    process.exit(1);
  }
}

async function build(): Promise<void> {
  const t0 = performance.now();
  const basePath = parseBaseArg();
  console.log(`Building NInfer Workstation site with base="${basePath}"...`);

  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  ensureDir(path.join(DIST_DIR, 'assets'));
  fs.copyFileSync(path.join(SITE_DIR, 'src', 'favicon.ico'), path.join(DIST_DIR, 'favicon.ico'));
  fs.copyFileSync(path.join(SITE_DIR, 'src', 'og-image.png'), path.join(DIST_DIR, 'og-image.png'));

  // 1. Copy CSS stylesheets
  for (const cssFile of ['tokens.css', 'landing.css', 'docs.css']) {
    fs.copyFileSync(
      path.join(SITE_DIR, 'src', 'styles', cssFile),
      path.join(DIST_DIR, 'assets', cssFile),
    );
  }

  // 2. Copy KaTeX CSS + fonts (offline-safe)
  const katexDist = path.join(SITE_DIR, 'node_modules', 'katex', 'dist');
  const katexOut = path.join(DIST_DIR, 'assets', 'katex');
  ensureDir(katexOut);
  fs.copyFileSync(path.join(katexDist, 'katex.min.css'), path.join(katexOut, 'katex.min.css'));
  copyDir(path.join(katexDist, 'fonts'), path.join(katexOut, 'fonts'));

  // 3. Copy the arcade previews and repo doc assets.
  copyDir(path.join(SITE_DIR, 'src', 'arcade'), path.join(DIST_DIR, 'assets', 'arcade'));
  copyDir(path.join(REPO_ROOT, 'docs', 'performance', 'assets'), path.join(DIST_DIR, 'assets', 'docs'));
  copyDir(path.join(REPO_ROOT, 'docs', 'maintainer', 'examples'), path.join(DIST_DIR, 'assets', 'examples'));

  // 4. Bundle client scripts with Bun.build
  await bundleClient('src/client/theme.ts', 'assets/theme.js');
  await bundleClient('src/client/landing-ui.ts', 'assets/landing.js');
  await bundleClient('src/client/docs-ui.ts', 'assets/docs.js');
  await bundleClient('src/client/mermaid-init.ts', 'assets/mermaid.js');

  // 5. Render bespoke Three.js r188 landing page
  const landingHtml = await renderLandingPage(basePath);
  fs.writeFileSync(path.join(DIST_DIR, 'index.html'), landingHtml, 'utf8');

  // 6. Compile all documentation pages + build search index
  const searchDocs: Array<{
    id: string;
    title: string;
    section: string;
    route: string;
    headings: string;
    excerpt: string;
  }> = [];

  let mermaidCount = 0;
  let mathCount = 0;

  for (let i = 0; i < ALL_DOCS.length; i += 1) {
    const item = ALL_DOCS[i];
    const sourcePath = path.join(REPO_ROOT, item.source);
    if (!fs.existsSync(sourcePath)) {
      console.warn(`Skipping missing doc source: ${item.source}`);
      continue;
    }

    const md = fs.readFileSync(sourcePath, 'utf8');
    const rendered = await renderMarkdownDoc(md, item.source, basePath, item.title);
    if (rendered.hasMermaid) mermaidCount += 1;
    if (rendered.hasMath) mathCount += 1;

    const groupTitle = GROUP_BY_SOURCE.get(item.source) ?? 'Documentation';
    const prev = i > 0 ? ALL_DOCS[i - 1] : null;
    const next = i < ALL_DOCS.length - 1 ? ALL_DOCS[i + 1] : null;

    const pageHtml = renderDocPage({
      basePath,
      item,
      groupTitle,
      title: rendered.title,
      html: rendered.html,
      headings: rendered.headings,
      prev,
      next,
      hasMermaid: rendered.hasMermaid,
      hasMath: rendered.hasMath,
    });

    const outDir = path.join(DIST_DIR, item.route);
    ensureDir(outDir);
    fs.writeFileSync(path.join(outDir, 'index.html'), pageHtml, 'utf8');

    searchDocs.push({
      id: String(i),
      title: item.title,
      section: groupTitle,
      route: item.route,
      headings: rendered.headings.map((h) => h.text).join(' '),
      excerpt: rendered.excerpt,
    });
  }

  // 7. Copy preserved interactive HTML demos untouched (except .md -> ../docs/ links)
  const demosOut = path.join(DIST_DIR, 'demos');
  ensureDir(demosOut);
  copyDir(path.join(REPO_ROOT, 'docs', 'arcade'), path.join(demosOut, 'arcade'));
  for (const name of ['index.html', ...DEMO_FILES.map((d) => d.file)]) {
    const srcFile = path.join(REPO_ROOT, 'docs', name);
    if (!fs.existsSync(srcFile)) continue;
    const raw = fs.readFileSync(srcFile, 'utf8');
    fs.writeFileSync(path.join(demosOut, name), rewriteDemoHtmlLinks(raw, name === 'index.html', basePath), 'utf8');
  }

  // 8. Emit search index, .nojekyll, and 404.html
  fs.writeFileSync(path.join(DIST_DIR, 'search-index.json'), JSON.stringify(searchDocs), 'utf8');
  fs.writeFileSync(path.join(DIST_DIR, '.nojekyll'), '', 'utf8');

  const notFoundHtml = `<!doctype html>
<html lang="en" data-base="${escapeAttr(basePath)}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Page not found · NInfer Workstation</title>
  ${renderSocialMeta({
    basePath,
    routePath: '404.html',
    title: 'Page not found · NInfer Workstation',
    description: 'Documentation and interactive site for NInfer Workstation.',
  })}
  ${THEME_BOOTSTRAP_INLINE}
  <link rel="stylesheet" href="${basePath}assets/tokens.css" />
  <link rel="stylesheet" href="${basePath}assets/landing.css" />
</head>
<body>
  ${renderHeader(basePath, 'docs', false)}
  <main id="main-content" class="landing-section landing-section-last" style="min-height:60vh;display:flex;flex-direction:column;justify-content:center;">
    <h1 style="margin:0 0 12px;font-family:var(--font-display);font-size:40px;letter-spacing:-0.03em;">Page not found</h1>
    <p style="margin:0 0 24px;color:var(--s-ink-2);max-width:52ch;">That route does not exist in this documentation build. Return to the landing page or browse the docs index.</p>
    <div style="display:flex;gap:20px;align-items:center;">
      <a class="btn-primary" href="${basePath}">Go to overview</a>
      <a class="link-quiet" href="${basePath}docs/">Browse docs</a>
    </div>
  </main>
  ${renderFooter(basePath)}
  ${renderSearchModal()}
  <script type="module" src="${basePath}assets/theme.js"></script>
</body>
</html>`;
  fs.writeFileSync(path.join(DIST_DIR, '404.html'), notFoundHtml, 'utf8');

  const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(
    `Done in ${elapsed}s: ${searchDocs.length} doc pages (${mermaidCount} mermaid, ${mathCount} math), ${DEMO_FILES.length + 1} demo pages.`,
  );
}

void build();
