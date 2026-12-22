import mermaid from 'mermaid';

const sources = Array.from(document.querySelectorAll('.mermaid-wrap pre.mermaid')).map((el) => ({
  el: el as HTMLElement,
  code: el.textContent ?? '',
}));

async function renderAll(): Promise<void> {
  if (sources.length === 0) return;
  const isDay = document.documentElement.dataset.theme === 'day';
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: isDay ? 'neutral' : 'dark',
    flowchart: {
      useMaxWidth: false,
      htmlLabels: true,
      nodeSpacing: 34,
      rankSpacing: 42,
    },
    themeVariables: isDay
      ? {
          primaryColor: '#ffffff',
          primaryBorderColor: '#c9c9ce',
          primaryTextColor: '#111111',
          lineColor: '#5b4cdb',
          secondaryColor: '#f2f2f3',
          tertiaryColor: '#fafafa',
          fontSize: '13px',
          fontFamily: 'Segoe UI Variable Text, Segoe UI, system-ui, sans-serif',
        }
      : {
          primaryColor: '#191919',
          primaryBorderColor: '#3b3b3b',
          primaryTextColor: '#f2f2f2',
          lineColor: '#9b91ff',
          secondaryColor: '#202020',
          tertiaryColor: '#111111',
          fontSize: '13px',
          fontFamily: 'Segoe UI Variable Text, Segoe UI, system-ui, sans-serif',
        },
  });

  for (let i = 0; i < sources.length; i += 1) {
    const item = sources[i];
    try {
      const id = `ninfer-mermaid-${i}-${Date.now()}`;
      const { svg } = await mermaid.render(id, item.code);
      const wrap = item.el.closest('.mermaid-wrap');
      if (wrap) {
        wrap.innerHTML = svg;
        const svgEl = wrap.querySelector('svg');
        if (svgEl) {
          svgEl.removeAttribute('height');
          svgEl.style.height = 'auto';
          svgEl.style.display = 'block';
          svgEl.style.margin = '0 auto';
          const vb = svgEl.getAttribute('viewBox')?.split(/[\s,]+/).map(Number);
          const vbW = vb && vb.length === 4 ? vb[2] : 0;
          if (vbW > 0 && vbW <= 620) {
            svgEl.style.width = `${Math.round(vbW)}px`;
            svgEl.style.maxWidth = '100%';
            svgEl.style.minWidth = '';
          } else if (vbW > 620) {
            svgEl.style.width = '100%';
            svgEl.style.maxWidth = '100%';
            svgEl.style.minWidth = '';
          }
        }
      }
    } catch {
      // keep raw pre text on parse failure
    }
  }
}

void renderAll();

window.addEventListener('ninfer:theme', () => {
  sources.forEach((item, i) => {
    const wraps = document.querySelectorAll('.mermaid-wrap');
    const wrap = wraps[i];
    if (wrap) {
      wrap.innerHTML = '';
      item.el.textContent = item.code;
      wrap.appendChild(item.el);
    }
  });
  void renderAll();
});
