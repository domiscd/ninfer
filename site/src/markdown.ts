import path from 'node:path';
import { Marked, type Tokens } from 'marked';
import katex from 'katex';
import { createHighlighter, type Highlighter } from 'shiki';
import { SOURCE_TO_ROUTE, DEMO_FILES } from './nav';

const GITHUB_BASE = 'https://github.com/igorls/ninfer/blob/workstation';
const GITHUB_TREE_BASE = 'https://github.com/igorls/ninfer/tree/workstation';
const DEMO_SET = new Set(['index.html', ...DEMO_FILES.map((d) => d.file)]);

const LANG_ALIASES: Record<string, string> = {
  sh: 'bash',
  shell: 'bash',
  zsh: 'bash',
  ps1: 'powershell',
  pwsh: 'powershell',
  yml: 'yaml',
  ts: 'typescript',
  js: 'javascript',
  cpp: 'cpp',
  'c++': 'cpp',
  c: 'c',
  py: 'python',
  md: 'markdown',
  text: 'text',
  txt: 'text',
  promql: 'text',
  ebnf: 'text',
  gbnf: 'text',
  http: 'http',
  cuda: 'cpp',
  cu: 'cpp',
};

export interface HeadingEntry {
  depth: 2 | 3;
  text: string;
  id: string;
}

export interface RenderedDoc {
  title: string;
  html: string;
  headings: HeadingEntry[];
  hasMermaid: boolean;
  hasMath: boolean;
  excerpt: string;
}

let highlighterPromise: Promise<Highlighter> | null = null;

export async function getSharedHighlighter(): Promise<Highlighter> {
  if (!highlighterPromise) {
    highlighterPromise = createHighlighter({
      themes: ['github-dark-default', 'github-light-default'],
      langs: [
        'bash',
        'powershell',
        'json',
        'python',
        'toml',
        'yaml',
        'typescript',
        'javascript',
        'cpp',
        'c',
        'http',
        'markdown',
        'diff',
        'sql',
        'xml',
        'html',
        'css',
      ],
    });
  }
  return highlighterPromise;
}

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function stripTags(html: string): string {
  return html.replace(/<[^>]+>/g, '').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

export function slugifyHeading(text: string): string {
  return text
    .toLowerCase()
    .trim()
    .replace(/[^\p{L}\p{N}\s-]/gu, '')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '') || 'section';
}

export function renderCodeWell(highlighter: Highlighter, code: string, rawLang = 'text'): string {
  const cleanLang = (rawLang.trim().split(/\s+/)[0] || 'text').toLowerCase();
  const mapped = LANG_ALIASES[cleanLang] ?? cleanLang;
  const displayLang = cleanLang === 'text' ? 'text' : cleanLang;

  let highlighted = '';
  if (mapped === 'text' || !highlighter.getLoadedLanguages().includes(mapped)) {
    highlighted = `<pre class="shiki"><code>${escapeHtml(code)}</code></pre>`;
  } else {
    highlighted = highlighter.codeToHtml(code, {
      lang: mapped,
      themes: {
        dark: 'github-dark-default',
        light: 'github-light-default',
      },
      defaultColor: false,
    });
  }

  return `<div class="code-well">
  <div class="code-well-head">
    <span>${escapeHtml(displayLang)}</span>
    <button type="button" class="code-copy-btn">Copy</button>
  </div>
  ${highlighted}
</div>`;
}

function isLikelyMath(expr: string): boolean {
  const t = expr.trim();
  if (!t) return false;
  // Skip shell variables, PowerShell syntax, env vars, currency
  if (/^(env:|LASTEXITCODE|\(|\{|PATH|HOME|PWD|LOCALAPPDATA|\d+[.,]?\d*\s*$)/i.test(t)) return false;
  if (/^\s|\s$/.test(expr)) return false;
  return true;
}

/**
 * Extract fenced code blocks, inline code spans, then replace display ($$...$$)
 * and inline ($...$) KaTeX math with placeholders before Marked runs.
 */
function preprocessMath(markdown: string): { text: string; tokens: Map<string, string>; hasMath: boolean } {
  const tokens = new Map<string, string>();
  let seq = 0;
  let hasMath = false;

  const stash = (rendered: string) => {
    const key = `@@NINFER_MATH_${seq++}@@`;
    tokens.set(key, rendered);
    return key;
  };

  // Temporarily protect fenced code blocks and inline code spans
  const codeStash = new Map<string, string>();
  let codeSeq = 0;
  let work = markdown.replace(/(`{3,}|~{3,})[\s\S]*?\1/g, (m) => {
    const k = `@@NINFER_CODE_${codeSeq++}@@`;
    codeStash.set(k, m);
    return k;
  });
  work = work.replace(/`[^`\n]+`/g, (m) => {
    const k = `@@NINFER_CODE_${codeSeq++}@@`;
    codeStash.set(k, m);
    return k;
  });

  // Display math $$...$$
  work = work.replace(/\$\$([\s\S]+?)\$\$/g, (_m, expr: string) => {
    hasMath = true;
    const html = katex.renderToString(expr.trim(), { displayMode: true, throwOnError: false });
    return `\n\n${stash(`<div class="math-display">${html}</div>`)}\n\n`;
  });

  // Inline math $...$ (single line, no leading/trailing space)
  work = work.replace(/(^|[^\\$])\$(?!\$)([^\n$]+?)\$(?!\$)/g, (full, prefix: string, expr: string) => {
    if (!isLikelyMath(expr)) return full;
    hasMath = true;
    const html = katex.renderToString(expr.trim(), { displayMode: false, throwOnError: false });
    return `${prefix}${stash(html)}`;
  });

  // Restore code blocks & spans untouched
  for (const [k, v] of codeStash.entries()) {
    work = work.replaceAll(k, () => v);
  }

  return { text: work, tokens, hasMath };
}

function resolveDocLink(href: string, sourceRel: string, basePath: string): string {
  if (!href) return href;
  if (href.startsWith('#') || href.startsWith('http://') || href.startsWith('https://') || href.startsWith('mailto:') || href.startsWith('data:')) {
    return href;
  }

  const hashIdx = href.indexOf('#');
  const rawPath = hashIdx >= 0 ? href.slice(0, hashIdx) : href;
  const hash = hashIdx >= 0 ? href.slice(hashIdx) : '';
  if (!rawPath) return hash;

  const sourceDir = path.posix.dirname(sourceRel.replace(/\\/g, '/'));
  const resolved = path.posix.normalize(path.posix.join(sourceDir, rawPath));

  // Direct hit against compiled docs routes (including README.md -> docs/overview/)
  if (SOURCE_TO_ROUTE.has(resolved)) {
    return `${basePath}${SOURCE_TO_ROUTE.get(resolved)!}${hash}`;
  }

  // Preserved interactive HTML demos
  if (resolved.startsWith('docs/')) {
    const sub = resolved.slice('docs/'.length);
    if (DEMO_SET.has(sub)) {
      return `${basePath}demos/${sub}${hash}`;
    }
    if (sub.startsWith('arcade/') && !sub.endsWith('.md')) {
      return `${basePath}demos/${sub}${hash}`;
    }
    // Performance SVG assets
    if (sub.startsWith('performance/assets/')) {
      return `${basePath}assets/docs/${path.posix.basename(sub)}`;
    }
    // Maintainer example JSON files (keep .md examples pointing to GitHub)
    if (sub.startsWith('maintainer/examples/') && !sub.endsWith('.md')) {
      return `${basePath}assets/examples/${path.posix.basename(sub)}`;
    }
  }

  // Any remaining relative path (examples/, model-cards/, tests/, bench/, tools/, designs/, research/, etc.)
  const cleanRepoPath = resolved.replace(/^\/+/, '').replace(/\/+$/, '');
  const isDir = rawPath.endsWith('/') || !path.posix.basename(cleanRepoPath).includes('.');
  const ghRoot = isDir ? GITHUB_TREE_BASE : GITHUB_BASE;
  return `${ghRoot}/${cleanRepoPath}${hash}`;
}

export async function renderMarkdownDoc(
  markdown: string,
  sourceRel: string,
  basePath: string,
  fallbackTitle: string,
): Promise<RenderedDoc> {
  const highlighter = await getSharedHighlighter();
  const { text: mathReady, tokens: mathTokens, hasMath } = preprocessMath(markdown);

  let hasMermaid = false;
  let title = fallbackTitle;
  let capturedH1 = false;
  const headings: HeadingEntry[] = [];
  const usedIds = new Map<string, number>();

  const uniqueSlug = (plain: string) => {
    const base = slugifyHeading(plain);
    const count = usedIds.get(base) ?? 0;
    usedIds.set(base, count + 1);
    return count === 0 ? base : `${base}-${count}`;
  };

  const marked = new Marked({ gfm: true, breaks: false });

  marked.use({
    renderer: {
      heading(token: Tokens.Heading) {
        const inner = this.parser.parseInline(token.tokens);
        const plain = stripTags(inner).trim();
        const id = uniqueSlug(plain);
        if (token.depth === 1 && !capturedH1) {
          title = plain;
          capturedH1 = true;
        }
        if (token.depth === 2 || token.depth === 3) {
          headings.push({ depth: token.depth, text: plain, id });
        }
        const anchor = token.depth >= 2 ? `<a class="heading-anchor" href="#${id}" aria-label="Link to ${escapeHtml(plain)}">#</a>` : '';
        return `<h${token.depth} id="${id}">${inner}${anchor}</h${token.depth}>\n`;
      },
      code(token: Tokens.Code) {
        const lang = (token.lang ?? '').trim().split(/\s+/)[0].toLowerCase();
        if (lang === 'mermaid') {
          hasMermaid = true;
          return `<div class="mermaid-wrap"><pre class="mermaid">${escapeHtml(token.text)}</pre></div>\n`;
        }
        return `${renderCodeWell(highlighter, token.text, lang || 'text')}\n`;
      },
      link(token: Tokens.Link) {
        const inner = this.parser.parseInline(token.tokens);
        const resolved = resolveDocLink(token.href, sourceRel, basePath);
        const isExt = /^https?:\/\//.test(resolved);
        const attrs = isExt ? ' target="_blank" rel="noopener"' : '';
        const titleAttr = token.title ? ` title="${escapeHtml(token.title)}"` : '';
        return `<a href="${escapeHtml(resolved)}"${titleAttr}${attrs}>${inner}</a>`;
      },
      image(token: Tokens.Image) {
        const resolved = resolveDocLink(token.href, sourceRel, basePath);
        const alt = escapeHtml(token.text ?? '');
        const titleAttr = token.title ? ` title="${escapeHtml(token.title)}"` : '';
        return `<img src="${escapeHtml(resolved)}" alt="${alt}"${titleAttr} loading="lazy" />`;
      },
      table(token: Tokens.Table) {
        const headCells = token.header
          .map((cell, i) => {
            const align = token.align[i] ? ` style="text-align:${token.align[i]}"` : '';
            return `<th${align}>${this.parser.parseInline(cell.tokens)}</th>`;
          })
          .join('');
        const rows = token.rows
          .map((row) => {
            const tds = row
              .map((cell, i) => {
                const align = token.align[i] ? ` style="text-align:${token.align[i]}"` : '';
                return `<td${align}>${this.parser.parseInline(cell.tokens)}</td>`;
              })
              .join('');
            return `<tr>${tds}</tr>`;
          })
          .join('\n');
        return `<div class="table-wrap"><table><thead><tr>${headCells}</tr></thead><tbody>\n${rows}\n</tbody></table></div>\n`;
      },
    },
  });

  let html = String(marked.parse(mathReady));
  for (const [k, v] of mathTokens.entries()) {
    html = html.replaceAll(k, () => v);
  }

  // Clean plain-text excerpt for client MiniSearch index
  const excerpt = stripTags(html)
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 650);

  return { title, html, headings, hasMermaid, hasMath, excerpt };
}
