import { DOC_GROUPS, type NavItem } from './nav';
import type { HeadingEntry } from './markdown';

export const SITE_ORIGIN = 'https://igorls.github.io';
const OG_IMAGE_ALT = 'NInfer Workstation Blackwell Memory Plinth showing model weights, paged KV cache, and protected desktop reserve';

export function renderSocialMeta(opts: {
  basePath: string;
  routePath: string;
  title: string;
  description: string;
}): string {
  const { basePath, routePath, title, description } = opts;
  const pageUrl = `${SITE_ORIGIN}${basePath}${routePath}`;
  const imageUrl = `${SITE_ORIGIN}${basePath}og-image.png`;
  return `<link rel="icon" href="${basePath}favicon.ico" />
  <meta name="theme-color" content="#111111" />
  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="NInfer Workstation" />
  <meta property="og:title" content="${escapeAttr(title)}" />
  <meta property="og:description" content="${escapeAttr(description)}" />
  <meta property="og:url" content="${escapeAttr(pageUrl)}" />
  <meta property="og:image" content="${escapeAttr(imageUrl)}" />
  <meta property="og:image:secure_url" content="${escapeAttr(imageUrl)}" />
  <meta property="og:image:type" content="image/png" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta property="og:image:alt" content="${OG_IMAGE_ALT}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="${escapeAttr(title)}" />
  <meta name="twitter:description" content="${escapeAttr(description)}" />
  <meta name="twitter:image" content="${escapeAttr(imageUrl)}" />
  <meta name="twitter:image:alt" content="${OG_IMAGE_ALT}" />`;
}

export function escapeAttr(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export const THEME_BOOTSTRAP_INLINE = `<script>(function(){try{var k='ninfer-docs-theme',s=localStorage.getItem(k);var t=(s==='day'||s==='night')?s:(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'day':'night');document.documentElement.dataset.theme=t;}catch(e){document.documentElement.dataset.theme='night';}})();</script>`;

export function renderHeader(basePath: string, active: 'home' | 'docs' | 'demos', showMobileMenu = false): string {
  const menuButton = showMobileMenu
    ? `<button type="button" class="icon-btn mobile-menu-btn" id="mobile-menu-btn" aria-label="Toggle documentation navigation" aria-expanded="false">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="3" y1="7" x2="21" y2="7"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="17" x2="21" y2="17"/></svg>
      </button>`
    : '';

  return `<a class="skip-link" href="#main-content">Skip to main content</a>
<header class="site-nav">
  <div style="display:flex;align-items:center;gap:12px;">
    ${menuButton}
    <a class="site-brand" href="${basePath}"><span class="site-mark" aria-hidden="true">n<span>.</span></span>NInfer Workstation</a>
  </div>
  <nav class="site-nav-links" aria-label="Primary navigation">
    <a href="${basePath}"${active === 'home' ? ' aria-current="page"' : ''}>Overview</a>
    ${active === 'home' ? `<a href="${basePath}#apis">APIs</a>` : ''}
    <a href="${basePath}#models">Models</a>
    ${active === 'home' ? `<a href="#demos">Arcade</a>` : ''}
    <a href="${basePath}docs/"${active === 'docs' ? ' aria-current="page"' : ''}>Docs</a>
    ${active === 'home' ? '' : `<a href="${basePath}demos/"${active === 'demos' ? ' aria-current="page"' : ''}>Demos</a>`}
    <a class="nav-target" href="https://github.com/igorls/ninfer" target="_blank" rel="noopener">${active === 'home' ? 'GitHub <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M3 13 13 3M4 3h9v9"/></svg>' : 'sm_120a'}</a>
  </nav>
  <div class="nav-actions">
    <button type="button" class="icon-btn" id="search-trigger" aria-label="Search documentation">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.2" y2="16.2"/></svg>
      <span class="search-label">Search</span>
      <kbd>/</kbd>
    </button>
    <button type="button" class="icon-btn" id="theme-toggle" aria-label="Switch to Day theme">
      <svg class="theme-icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
      <svg class="theme-icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="4.93" y1="4.93" x2="7.05" y2="7.05"/><line x1="16.95" y1="16.95" x2="19.07" y2="19.07"/><line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/><line x1="4.93" y1="19.07" x2="7.05" y2="16.95"/><line x1="16.95" y1="7.05" x2="19.07" y2="4.93"/></svg>
    </button>
  </div>
</header>`;
}

export function renderSearchModal(): string {
  return `<div class="search-backdrop" id="search-backdrop" hidden>
  <div class="search-dialog" role="dialog" aria-modal="true" aria-label="Search documentation">
    <div class="search-input-row">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.2" y2="16.2"/></svg>
      <input id="search-input" class="search-input" type="search" placeholder="Search guides, APIs, models, benchmarks..." autocomplete="off" spellcheck="false" />
    </div>
    <div class="search-results" id="search-results" role="listbox"></div>
    <div class="search-footer">
      <span>Enter to open · Up/Down to navigate</span>
      <span>Esc to close</span>
    </div>
  </div>
</div>`;
}

export function renderFooter(basePath: string): string {
  return `<footer class="site-footer">
  <span>NInfer Workstation (<span class="mono">igorls/ninfer</span>) · Fork of <a href="https://github.com/Neroued/ninfer" target="_blank" rel="noopener">Neroued/ninfer</a></span>
  <div class="site-footer-links">
    <a href="https://github.com/igorls/ninfer/releases" target="_blank" rel="noopener">Releases</a>
    <a href="${basePath}docs/">Documentation</a>
    <a href="${basePath}docs/performance/">Benchmarks</a>
    <a href="${basePath}demos/">Interactive demos</a>
    <a href="https://github.com/igorls/ninfer" target="_blank" rel="noopener">GitHub</a>
  </div>
</footer>`;
}

export interface DocPageInput {
  basePath: string;
  item: NavItem;
  groupTitle: string;
  title: string;
  html: string;
  headings: HeadingEntry[];
  prev: NavItem | null;
  next: NavItem | null;
  hasMermaid: boolean;
  hasMath: boolean;
}

export function renderDocPage(input: DocPageInput): string {
  const { basePath, item, groupTitle, title, html, headings, prev, next, hasMermaid, hasMath } = input;

  const sidebarHtml = DOC_GROUPS.map((group) => {
    const links = group.items
      .map((entry) => {
        const current = entry.route === item.route ? ' aria-current="page"' : '';
        return `<li><a class="sidebar-link" href="${basePath}${entry.route}"${current}>${escapeAttr(entry.title)}</a></li>`;
      })
      .join('\n');
    return `<section class="sidebar-group">
      <h2 class="sidebar-group-title">${escapeAttr(group.title)}</h2>
      <ul class="sidebar-list">${links}</ul>
    </section>`;
  }).join('\n');

  const demoSidebarGroup = `<section class="sidebar-group">
    <h2 class="sidebar-group-title">Interactive demos</h2>
    <ul class="sidebar-list">
      <li><a class="sidebar-link" href="${basePath}demos/">Decision Arcade (9 live pages)</a></li>
    </ul>
  </section>`;

  const tocHtml =
    headings.length > 0
      ? `<nav aria-label="On this page">
      <h2 class="toc-title">On this page</h2>
      <ul class="toc-list">
        ${headings
          .map(
            (h) =>
              `<li><a class="toc-link depth-${h.depth}" href="#${h.id}">${escapeAttr(h.text)}</a></li>`,
          )
          .join('\n')}
      </ul>
    </nav>`
      : '';

  const sourceHref = `https://github.com/igorls/ninfer/blob/workstation/${item.source}`;
  const pagerHtml = `<nav class="docs-pager" aria-label="Adjacent pages">
    ${
      prev
        ? `<a class="pager-link prev" href="${basePath}${prev.route}"><span class="pager-dir">Previous</span><span class="pager-title">${escapeAttr(prev.title)}</span></a>`
        : '<span></span>'
    }
    ${
      next
        ? `<a class="pager-link next" href="${basePath}${next.route}"><span class="pager-dir">Next</span><span class="pager-title">${escapeAttr(next.title)}</span></a>`
        : ''
    }
  </nav>`;

  const katexLink = hasMath
    ? `<link rel="stylesheet" href="${basePath}assets/katex/katex.min.css" />`
    : '';
  const mermaidScript = hasMermaid
    ? `<script type="module" src="${basePath}assets/mermaid.js"></script>`
    : '';

  const docTitle = `${title} · NInfer Workstation`;
  const docDescription = `${title} documentation for NInfer Workstation (${groupTitle}).`;
  return `<!doctype html>
<html lang="en" data-base="${escapeAttr(basePath)}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${escapeAttr(docTitle)}</title>
  <meta name="description" content="${escapeAttr(docDescription)}" />
  ${renderSocialMeta({ basePath, routePath: item.route, title: docTitle, description: docDescription })}
  ${THEME_BOOTSTRAP_INLINE}
  <link rel="stylesheet" href="${basePath}assets/tokens.css" />
  <link rel="stylesheet" href="${basePath}assets/docs.css" />
  ${katexLink}
</head>
<body>
  ${renderHeader(basePath, 'docs', true)}
  <div class="sidebar-backdrop" id="sidebar-backdrop"></div>
  <div class="docs-shell">
    <aside class="docs-sidebar" aria-label="Documentation navigation">
      ${sidebarHtml}
      ${demoSidebarGroup}
    </aside>
    <main class="docs-main" id="main-content">
      <div class="prose">
        <p class="docs-breadcrumb"><a href="${basePath}docs/">Docs</a> / ${escapeAttr(groupTitle)}</p>
        <article>${html}</article>
      </div>
      ${pagerHtml}
    </main>
    <aside class="docs-toc" aria-label="Table of contents">
      ${tocHtml}
      <p class="docs-meta-source"><a href="${sourceHref}" target="_blank" rel="noopener">View source on GitHub</a></p>
    </aside>
  </div>
  ${renderFooter(basePath)}
  ${renderSearchModal()}
  <script type="module" src="${basePath}assets/theme.js"></script>
  <script type="module" src="${basePath}assets/docs.js"></script>
  ${mermaidScript}
</body>
</html>`;
}
