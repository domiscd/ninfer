import MiniSearch from 'minisearch';

const STORAGE_KEY = 'ninfer-docs-theme';

export function getTheme(): 'night' | 'day' {
  return document.documentElement.dataset.theme === 'day' ? 'day' : 'night';
}

export function setTheme(theme: 'night' | 'day', persist = true): void {
  document.documentElement.dataset.theme = theme;
  if (persist) {
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      // ignore storage restrictions
    }
  }
  const btn = document.getElementById('theme-toggle');
  if (btn) {
    btn.setAttribute('aria-label', theme === 'day' ? 'Switch to Night theme' : 'Switch to Day theme');
    btn.setAttribute('title', theme === 'day' ? 'Switch to Night theme' : 'Switch to Day theme');
  }
  window.dispatchEvent(new CustomEvent('ninfer:theme', { detail: { theme } }));
}

function initThemeToggle(): void {
  const btn = document.getElementById('theme-toggle');
  if (!btn) return;
  const current = getTheme();
  btn.setAttribute('aria-label', current === 'day' ? 'Switch to Night theme' : 'Switch to Day theme');
  btn.addEventListener('click', () => {
    setTheme(getTheme() === 'day' ? 'night' : 'day', true);
  });
}

function initCodeCopy(): void {
  document.addEventListener('click', async (event) => {
    const target = event.target as HTMLElement | null;
    const btn = target?.closest('.code-copy-btn') as HTMLButtonElement | null;
    if (!btn) return;
    const well = btn.closest('.code-well');
    const code = well?.querySelector('pre code') ?? well?.querySelector('pre');
    if (!code) return;
    const text = code.textContent ?? '';
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    const prev = btn.textContent;
    btn.textContent = 'Copied';
    btn.classList.add('copied');
    window.setTimeout(() => {
      btn.textContent = prev || 'Copy';
      btn.classList.remove('copied');
    }, 1500);
  });
}

interface SearchDoc {
  id: string;
  title: string;
  section: string;
  route: string;
  headings: string;
  excerpt: string;
}

let searchIndexPromise: Promise<{ mini: MiniSearch<SearchDoc>; docs: Map<string, SearchDoc> }> | null = null;

function getBasePath(): string {
  return document.documentElement.dataset.base || '/';
}

function loadSearchIndex() {
  if (!searchIndexPromise) {
    searchIndexPromise = (async () => {
      const base = getBasePath();
      const res = await fetch(`${base}search-index.json`);
      const list: SearchDoc[] = await res.json();
      const mini = new MiniSearch<SearchDoc>({
        fields: ['title', 'section', 'headings', 'excerpt'],
        storeFields: ['id', 'title', 'section', 'route', 'excerpt'],
        searchOptions: {
          boost: { title: 4, headings: 2.2, section: 1.4 },
          fuzzy: 0.2,
          prefix: true,
        },
      });
      mini.addAll(list);
      const docs = new Map(list.map((d) => [d.id, d]));
      return { mini, docs };
    })();
  }
  return searchIndexPromise;
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function initSearchModal(): void {
  const trigger = document.getElementById('search-trigger');
  const backdrop = document.getElementById('search-backdrop');
  const input = document.getElementById('search-input') as HTMLInputElement | null;
  const resultsEl = document.getElementById('search-results');
  if (!trigger || !backdrop || !input || !resultsEl) return;

  let activeIdx = 0;
  let currentLinks: HTMLAnchorElement[] = [];

  const setActive = (idx: number) => {
    currentLinks.forEach((el, i) => {
      el.setAttribute('aria-selected', i === idx ? 'true' : 'false');
    });
    activeIdx = idx;
    currentLinks[idx]?.scrollIntoView({ block: 'nearest' });
  };

  const renderQuery = async (raw: string) => {
    const base = getBasePath();
    const { mini, docs } = await loadSearchIndex();
    const q = raw.trim();
    const items: SearchDoc[] = q
      ? mini.search(q).slice(0, 14).map((hit) => docs.get(String(hit.id))!).filter(Boolean)
      : Array.from(docs.values()).slice(0, 10);

    if (items.length === 0) {
      resultsEl.innerHTML = `<div class="search-empty">No matching documentation pages for "${escapeHtml(q)}".</div>`;
      currentLinks = [];
      return;
    }

    resultsEl.innerHTML = items
      .map(
        (doc, idx) => `<a class="search-item" role="option" aria-selected="${idx === 0}" href="${base}${doc.route}">
          <div class="search-item-title">
            <span>${escapeHtml(doc.title)}</span>
            <span class="search-item-section">${escapeHtml(doc.section)}</span>
          </div>
          <div class="search-item-snippet">${escapeHtml(doc.excerpt)}</div>
        </a>`,
      )
      .join('');
    currentLinks = Array.from(resultsEl.querySelectorAll('a.search-item'));
    activeIdx = 0;
  };

  const openModal = () => {
    backdrop.hidden = false;
    input.focus();
    input.select();
    void renderQuery(input.value);
  };

  const closeModal = () => {
    backdrop.hidden = true;
    trigger.focus();
  };

  trigger.addEventListener('click', openModal);
  backdrop.addEventListener('click', (event) => {
    if (event.target === backdrop) closeModal();
  });
  input.addEventListener('input', () => {
    void renderQuery(input.value);
  });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      closeModal();
    } else if (event.key === 'ArrowDown' && currentLinks.length > 0) {
      event.preventDefault();
      setActive((activeIdx + 1) % currentLinks.length);
    } else if (event.key === 'ArrowUp' && currentLinks.length > 0) {
      event.preventDefault();
      setActive((activeIdx - 1 + currentLinks.length) % currentLinks.length);
    } else if (event.key === 'Enter' && currentLinks[activeIdx]) {
      event.preventDefault();
      currentLinks[activeIdx].click();
    }
  });

  document.addEventListener('keydown', (event) => {
    const target = event.target as HTMLElement | null;
    const isInput =
      target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
    if ((event.key === 'k' && (event.metaKey || event.ctrlKey)) || (event.key === '/' && !isInput)) {
      event.preventDefault();
      if (backdrop.hidden) openModal();
      else closeModal();
    } else if (event.key === 'Escape' && !backdrop.hidden) {
      event.preventDefault();
      closeModal();
    }
  });
}

function initMobileNavDrawer(): void {
  const drawer = document.getElementById('mobile-nav-drawer');
  const backdrop = document.getElementById('mobile-nav-backdrop');
  const menuBtn = document.getElementById('mobile-menu-btn');
  if (!drawer || !backdrop || !menuBtn) return;

  const setOpen = (open: boolean) => {
    document.body.classList.toggle('nav-drawer-open', open);
    menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };

  menuBtn.addEventListener('click', () => {
    setOpen(!document.body.classList.contains('nav-drawer-open'));
  });
  backdrop.addEventListener('click', () => setOpen(false));
  drawer.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => setOpen(false));
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && document.body.classList.contains('nav-drawer-open')) {
      setOpen(false);
    }
  });
}

initThemeToggle();
initCodeCopy();
initSearchModal();
initMobileNavDrawer();
