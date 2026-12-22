import { devices } from '../landing-models';
import { initPlinthScene } from './plinth-scene';

function initTabs(selector: string, onChange: (index: number) => void) {
  const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>(selector));
  function select(index: number, focus = false) {
    if (!tabs[index]) return;
    tabs.forEach((tab, i) => {
      tab.tabIndex = index === i ? 0 : -1;
      tab.setAttribute('aria-selected', String(index === i));
    });
    onChange(index);
    if (focus) tabs[index].focus();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(i));
    tab.addEventListener('keydown', event => {
      const keys: Record<string, number> = {
        ArrowLeft: (i + tabs.length - 1) % tabs.length,
        ArrowRight: (i + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      };
      if (event.key in keys) {
        event.preventDefault();
        select(keys[event.key], true);
      }
    });
  });
  return select;
}

const panels = document.querySelectorAll<HTMLElement>('.protocol-panel');
const selectProtocol = initTabs('.protocol-tab', index => {
  panels.forEach((panel, i) => { panel.hidden = i !== index; });
});

const overlayPicker = document.querySelector<HTMLFieldSetElement>('.overlay-picker')!;
function displayOverlay() {
  const spec = overlayPicker.querySelector<HTMLInputElement>('input:checked')!.value;
  const alias = `default:${spec}`;
  document.querySelectorAll('#chat-alias, [data-chat-model]').forEach(el => { el.textContent = alias; });
  document.getElementById('overlay-detail')!.textContent = spec === 'stock'
    ? 'Stock bypasses any default overlay for this chat.'
    : spec.includes('+kb')
      ? 'Load the style adapter and the kb knowledge cartridge first. Chat uses both, with style at 0.85.'
      : 'Load an adapter named style first. Chat applies it at a scale of 0.85.';
}
overlayPicker.addEventListener('change', () => {
  displayOverlay();
  if (document.getElementById('proto-chat')!.hidden) selectProtocol(0);
});
displayOverlay();

const filters = document.querySelector<HTMLFieldSetElement>('.gpu-filter')!;
function filterBenchmarks() {
  const gpu = filters.querySelector<HTMLInputElement>('input:checked')!.value;
  document.querySelectorAll<HTMLTableRowElement>('.spec-table tbody tr').forEach(row => {
    row.hidden = !!gpu && row.dataset.gpu !== gpu;
  });
}
filters.addEventListener('change', filterBenchmarks);
filterBenchmarks();

const games = document.querySelectorAll<HTMLAnchorElement>('.demo-grid a[data-game]');
const randomGame = document.getElementById('random-game')!;
randomGame.hidden = !games.length;
randomGame.addEventListener('click', () => {
  games[Math.floor(Math.random() * games.length)].click();
});

async function initModels() {
  const byId = (id: string) => document.getElementById(id)!;
  const wrap = byId('plinth-canvas-wrap');
  const inspect = byId('plinth-inspect');
  const hold = byId('plinth-hold');
  const layers = byId('plinth-layers');
  const metrics = document.querySelectorAll('.rail-items > div');
  const picker = document.querySelector<HTMLElement>('.device-picker')!;
  const modelLabels = document.querySelectorAll<HTMLElement>('.model-tab span');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let paused = motion.matches;
  let exploded = false;
  let presets = devices[0].presets;
  let active = presets[0];
  let scene: Awaited<ReturnType<typeof initPlinthScene>> = null;

  function updateScene() {
    hold.setAttribute('aria-pressed', String(paused));
    hold.querySelector('span')!.textContent = paused ? 'Resume' : 'Pause';
    hold.title = paused ? 'Resume the animation' : 'Pause the animation';
    layers.setAttribute('aria-pressed', String(exploded));
    layers.querySelector('span')!.textContent = exploded ? 'Assemble' : 'Explode';
    layers.title = exploded ? 'Bring the layers together' : 'Separate the memory layers';
    scene?.update(active, paused, exploded, motion.matches);
  }

  const select = initTabs('.model-tab', index => {
    active = presets[index];
    byId('model-panel').setAttribute('aria-labelledby', `model-${index}`);
    byId('plinth-config').textContent = `${active.mode} · ${active.context}`;
    byId('label-weights').textContent = active.weights;
    byId('label-cache').textContent = active.cache;
    byId('label-reserve').textContent = active.reserve;
    byId('proof-rail-source').setAttribute('href', `${document.documentElement.dataset.base}docs/${active.report}`);
    metrics.forEach((item, i) => {
      const [label, value, series] = active.metrics[i];
      const term = item.querySelector('dt')!;
      term.className = series || '';
      term.textContent = label;
      item.querySelector('dd')!.textContent = value;
    });
    inspect.textContent = 'Drag to rotate';
    updateScene();
  });

  function changeDevice() {
    const index = Number(picker.querySelector<HTMLInputElement>('input:checked')!.value);
    presets = devices[index].presets;
    byId('fallback-capacity').textContent = devices[index].capacity;
    modelLabels.forEach((label, i) => { label.textContent = presets[i].tab; });
    // Keep the same model across GPUs only when the other card has a recorded run.
    select(Math.max(0, presets.findIndex(p => p.name === active.name)));
  }
  picker.addEventListener('change', changeDevice);
  changeDevice();

  document.addEventListener('keydown', event => {
    const target = event.target as HTMLElement;
    if (event.ctrlKey || event.altKey || event.metaKey || event.repeat ||
        target.isContentEditable || target.closest('input:not([name="device"]), textarea, select, [role="dialog"]')) return;
    if (/^[1-4]$/.test(event.key)) select(Number(event.key) - 1, target.matches('.model-tab'));
  });
  hold.addEventListener('click', () => { paused = !paused; updateScene(); });
  layers.addEventListener('click', () => { exploded = !exploded; updateScene(); });
  motion.addEventListener('change', () => { paused = motion.matches; updateScene(); });

  scene = await initPlinthScene(wrap, text => {
    const caption = text || 'Drag to rotate';
    if (inspect.textContent !== caption) inspect.textContent = caption;
  });
  updateScene();
}

void initModels();
