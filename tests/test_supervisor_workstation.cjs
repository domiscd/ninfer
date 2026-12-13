// Opt-in browser smoke test against a local, running workstation. See tests/README.md.
const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');

const root = new URL(process.argv[2]);
assert(['127.0.0.1', 'localhost', '[::1]'].includes(root.hostname) && root.pathname === '/' && !root.hash && !root.search);
const candidate = process.argv[3];
const views = ['overview', 'chat', 'ocr', 'embeddings', 'connect', 'api', 'diagnostics', 'diagnostics/log', 'diagnostics/engine',
  'diagnostics/accel', 'diagnostics/experts', 'settings', 'settings/model', 'settings/overlays', 'settings/memory',
  'settings/requests', 'settings/access', 'settings/frontends', 'settings/logs'];

async function check(browser, width, height, colorScheme) {
  const page = await browser.newPage({viewport: {width, height}, colorScheme, reducedMotion: width < 800 ? 'reduce' : 'no-preference'});
  page.setDefaultTimeout(9000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {value: {writeText: async text => { window.copied = text; }}});
  });
  // Even a broken handler must never save settings, launch a process or restart the engine here.
  await page.route('**/*', route => {
    const req = route.request(), url = new URL(req.url());
    if (url.origin !== root.origin || req.method() !== 'GET') {
      errors.push('Unexpected request ' + req.method() + ' ' + url.pathname);
      return route.abort();
    }
    if (candidate && url.pathname === '/') return route.fulfill({path: candidate, contentType: 'text/html'});
    return route.continue();
  });
  const by = selector => page.locator(selector);
  // Exercise a cold Settings link before any in-page navigation has initialized the controls.
  const config = page.waitForResponse(new URL('api/config', root).href);
  await page.goto(root.href + '#settings/memory', {waitUntil: 'domcontentloaded'});
  const {schema} = await (await config).json();
  const lanesSpec = schema.find(s => s.key === 'max_concurrency');
  await by('#mem-lanes input').first().waitFor({state: 'attached'});
  await page.waitForFunction(() => document.querySelector('#live-label').textContent === 'Live');
  assert.equal(await by('#mem-lanes input').count(), lanesSpec.max - lanesSpec.min + 1);
  assert.equal(await by('#mem-lanes input').last().getAttribute('value'), String(lanesSpec.max));
  async function go(hash) {
    const [view, sub] = hash.split('/');
    await page.evaluate(route => { location.hash = route; }, hash);
    await by('#view-' + view).waitFor();
    await by('[data-view="' + view + '"][aria-current=page]').waitFor();
    if (view === 'diagnostics') await by('[data-diag-page="' + (sub || 'findings') + '"]').waitFor();
    if (view === 'settings') await by('#param-max_concurrency').waitFor({state: 'attached'});
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  }
  // Measure the visible surface itself. Its wide parent can conceal an inset or capped sheet.
  const titles = {overview: 'Monitor', chat: 'Chat', ocr: 'Document OCR', embeddings: 'Embeddings', connect: 'Connect an app',
    api: 'API test bench', diagnostics: 'Diagnose', settings: 'Settings'};
  let reference;
  async function checkFrame(route) {
    const current = route.split('/')[0];
    const frame = await page.evaluate(async () => {
      const measure = () => {
        const main = document.querySelector('main');
        const view = main.querySelector('.view:not([hidden])');
        const panel = view.querySelector('.monitor-grid,.cdu,.s-page') || view;
        const title = document.querySelector('#page-title');
        const status = document.querySelector('.fma-engine-state').getBoundingClientRect();
        const t = title.getBoundingClientRect(), box = panel.getBoundingClientRect();
        const base = main.getBoundingClientRect();
        const css = getComputedStyle(title);
        return {title: title.textContent, x: t.left, y: t.top, font: css.fontSize, weight: css.fontWeight,
          left: box.left - base.left, right: base.right - box.right, width: box.width, top: box.top,
          offset: main.scrollTop, misaligned: Math.abs(t.left - box.left) > 1 || Math.abs(status.left - t.left) > 1};
      };
      const first = measure();
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      return [first, measure()];
    });
    const context = width + 'px ' + route;
    assert.deepEqual(frame[0], frame[1], context + ' layout shifted during navigation');
    const {title, ...geometry} = frame[1];
    assert.equal(title, titles[current], context);
    assert(!geometry.misaligned && geometry.offset === 0, context + ' title alignment or scroll position');
    assert(geometry.left >= 0 && geometry.left <= 28 && Math.abs(geometry.left - geometry.right) <= 1,
      context + ' page must fill the workspace with equal margins ' + JSON.stringify(geometry));
    reference ??= geometry;
    assert.deepEqual(geometry, reference, context + ' frame changed');
  }
  for (const view of views) {
    await go(view);
    await checkFrame(view);
    const issues = await page.evaluate(() => {
      const list = [];
      for (const el of document.querySelectorAll('body,.glareshield,.fma,.page-header,.live-band,#main,.view:not([hidden]),#set-body,.display,.readouts')) {
        if (el.clientWidth && el.scrollWidth > el.clientWidth + 2) list.push((el.id || el.className) + ' horizontal overflow');
      }
      for (const selector of ['.display-memory', '.display-rates', '.display-sidecars']) {
        const card = document.querySelector(selector);
        if (!card.clientWidth) continue;
        const sections = [...card.children].filter(el => el.offsetHeight);
        for (let i = 1; i < sections.length; ++i) {
          if (sections[i].getBoundingClientRect().top < sections[i - 1].getBoundingClientRect().bottom - 1)
            list.push(selector + ' overlapping sections');
        }
        const chart = card.querySelector('.trace');
        if (chart && (chart.clientHeight < 90 || chart.getBoundingClientRect().bottom > chart.parentElement.getBoundingClientRect().bottom + 1))
          list.push(selector + ' chart clipped');
        if (getComputedStyle(card).overflowY === 'visible' && card.scrollHeight > card.clientHeight + 2)
          list.push(selector + ' content spills into next panel');
      }
      return list;
    });
    assert.deepEqual(issues, [], width + ' ' + view + ' ' + issues.join(', '));
  }
  // Use the actual links in both directions, including after scrolling long pages.
  const pages = Object.keys(titles);
  let transitions = 0;
  for (const [i, from] of pages.entries()) {
    await go(from);
    for (const to of pages.slice(i + 1)) {
      for (const target of [to, from]) {
        await by('#main').evaluate(el => { el.scrollTop = el.scrollHeight; });
        await by('[data-view="' + target + '"]').click();
        await by('#view-' + target).waitFor();
        await checkFrame(target);
        transitions++;
      }
    }
  }
  await go('overview');
  await page.goBack();
  await by('#view-settings').waitFor();
  await checkFrame('settings');
  await page.goForward();
  await by('#view-overview').waitFor();
  await checkFrame('overview');
  console.log(width, transitions, 'link transitions plus history passed', reference.width, 'px wide, top', reference.top);
  await by('#display-mode').click();
  await by('#explain-toggle').click();
  assert(await by('#main-rates-note').isVisible());
  await by('#explain-toggle').click();
  if (await by('#engine-toggle').isVisible()) {
    await by('#engine-toggle').click();
    assert(await by('#fma-api-copy').isVisible());
    await page.keyboard.press('Escape');
    assert(await by('#fma-api-copy').isHidden());
  }
  const rates = by('.sidecar-chart').first();
  if (await rates.isVisible()) {
    await rates.focus();
    await page.keyboard.press('Enter');
    assert.equal(await rates.getAttribute('aria-pressed'), 'true');
    assert(await rates.evaluate(el => document.activeElement === el));
    await page.keyboard.press('Enter');
    assert.equal(await rates.getAttribute('aria-pressed'), 'false');
    const selected = by('.rate-tab[aria-selected=true]');
    await selected.focus();
    await page.keyboard.press('End');
    assert(await selected.evaluate(b => b === b.parentElement.lastElementChild && b === document.activeElement));
    await page.keyboard.press('Home');
    assert(await selected.evaluate(b => b === b.parentElement.firstElementChild && b === document.activeElement));
  }
  await go('chat');
  assert(await by('#chat-send').evaluate(el => el.getBoundingClientRect().bottom <= innerHeight));
  if (await by('#chat-settings-toggle').isVisible()) {
    await by('#chat-settings-toggle').click();
    await by('#chat-back').click();
  }
  await by('#chat-input').fill('First line');
  await by('[data-starter]').first().click();
  const draft = await by('#chat-input').inputValue();
  assert(draft.startsWith('First line\n'));
  await by('#chat-inspect').click();
  await by('#view-api').waitFor();
  assert.equal(JSON.parse(await by('#bench-body').inputValue()).messages.at(-1).content, draft);
  await by('#bench-body').fill('{');
  assert(await by('#bench-body.invalid').isVisible());
  if (await by('#bench-toggle').isVisible()) await by('#bench-toggle').click();
  await by('#bench-filter').fill('/v1/models');
  await by('.bench-ep').first().click();
  assert.equal(await by('#bench-path').inputValue(), '/v1/models');
  await by('#bench-send').click();
  await page.waitForFunction(() => document.querySelector('#bench-code').textContent === 'HTTP 200');
  await go('connect');
  await page.waitForFunction(() => !document.querySelector('#copy-model').disabled);
  await by('#copy-model').click();
  assert.equal(await page.evaluate(() => window.copied), await by('#connect-model').inputValue());
  await by('#copy-address').click();
  assert.equal(await page.evaluate(() => window.copied), await by('#api-address').inputValue());
  await go('diagnostics');
  if (await by('#findings-review').isVisible()) {
    await by('#findings-review').click();
    assert.equal(await by('.finding:visible .finding-sev:is(.info,.notice)').count(), 0);
    await by('.finding:visible summary').first().click();
    assert(await by('.finding:visible details[open] pre').first().isVisible());
    await by('#findings-review').click();
  }
  await by('[data-diag="log"]').click();
  await by('[data-filter="req"]').click();
  assert.equal(await by('[data-filter="req"]').getAttribute('aria-pressed'), 'true');
  await by('#log-search').fill('request');
  await go('settings');
  if (await by('#set-jump').isVisible()) await by('#set-jump').selectOption('memory');
  else await by('.s-link[data-section="memory"]').click();
  await page.waitForURL('**/#settings/memory');
  await by('#set-find').fill('--max-concurrency');
  assert(await by('#row-lanes').isVisible());
  assert(await by('#set-logs').isHidden());
  const lanes = '#mem-lanes input';
  const before = await by(lanes + ':checked').inputValue();
  await by(lanes + ':not(:checked)').first().check();
  assert(await by('#settings-dirty').isVisible());
  await by('#cfg-revert').click();
  assert.equal(await by(lanes + ':checked').inputValue(), before);
  assert(await by('#settings-dirty').isHidden());
  assert.deepEqual(errors, []);
  console.log(width, height, colorScheme, views.length, 'routes and interactions passed');
  await page.close();
}

(async () => {
  const browser = await chromium.launch();
  try {
    await check(browser, 1776, 1199, 'dark');
    await check(browser, 768, 1024, 'light');
    await check(browser, 320, 740, 'light');
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
