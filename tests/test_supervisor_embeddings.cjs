// Opt-in local test. Submits synthetic queries to the workstation and its embedding sidecar.
const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');

const root = new URL(process.argv[2]);
const engine = new URL(process.argv[3]);
for (const url of [root, engine]) {
  assert(url.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(url.hostname) &&
         url.pathname === '/' && !url.hash && !url.search && !url.username && !url.password);
}

// Calculate each cosine independently from a second call to the public endpoint.
async function reference(input, dimensions) {
  const response = await fetch(new URL('v1/embeddings', engine), {
    method: 'POST', redirect: 'error', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({input, model:'embeddinggemma-2', dimensions})
  });
  assert.equal(response.status, 200);
  const result = await response.json();
  const vectors = result.data.sort((a,b) => a.index - b.index).map(d => d.embedding);
  const unit = vectors.map(v => {
    const norm = Math.hypot(...v);
    return v.map(x => x / norm);
  });
  const scores = unit.slice(1).map((v,i) => ({
    passage:i+1, text:input[i+1], score:v.reduce((s,x,j) => s + x * unit[0][j], 0)
  })).sort((a,b) => b.score - a.score || a.passage - b.passage);
  return {size:vectors[0].length, tokens:result.usage.prompt_tokens, scores};
}

async function check(browser, width, height) {
  const page = await browser.newPage({viewport:{width,height}, colorScheme:width > 800 ? 'dark' : 'light'});
  page.setDefaultTimeout(12000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {value: {writeText: async text => { window.copied = text; }}});
  });
  const by = selector => page.locator(selector);
  const endpoint = new URL('api/embeddings', root).href;
  await page.route('**/*', route => {
    const req = route.request();
    if (new URL(req.url()).origin === root.origin &&
        (req.method() === 'GET' || (req.method() === 'POST' && req.url() === endpoint))) {
      return route.continue();
    }
    errors.push('Unexpected ' + req.method() + ' ' + req.url());
    return route.abort();
  });
  await page.goto(root.href, {waitUntil:'domcontentloaded'});
  await by('.sidecar-actions a[href="#embeddings"]').click();
  await by('#emb-ready.ok').waitFor();
  const query = by('#emb-query'), passages = by('#emb-passages'), compare = by('#emb-compare');
  const results = by('#emb-results > li');
  assert(await compare.isDisabled());
  await by('#emb-example').click();
  await results.first().waitFor();
  const sample = [await query.inputValue(), ...(await passages.inputValue()).split('\n')];
  const verify = async (input, dimensions) => {
    const ref = await reference(input, dimensions);
    const summary = await by('#emb-summary').innerText();
    assert(summary.includes(ref.size + ' dimensions') && summary.includes(ref.tokens + ' tokens') &&
           /\d+ ms round trip/.test(summary), summary);
    assert.equal(await results.count(), ref.scores.length);
    const actual = await results.evaluateAll(rows => rows.map(el => ({
      passage:el.querySelector('span').textContent, text:el.querySelector('p').textContent,
      score:Number(el.querySelector('strong').textContent)
    })));
    for (const [i, expected] of ref.scores.entries()) {
      assert.equal(actual[i].passage, 'Passage ' + expected.passage);
      assert.equal(actual[i].text, expected.text);
      assert(Math.abs(actual[i].score - expected.score) <= 0.0000051, JSON.stringify({actual:actual[i], expected}));
    }
    console.log(width, summary, actual.map(r => r.passage + ' ' + r.score).join(', '));
  };
  await verify(sample);
  await by('#emb-copy-scores').click();
  const copied = JSON.parse(await page.evaluate(() => window.copied));
  assert.equal(copied.length, sample.length - 1);
  assert.equal(copied[0].text, await results.first().locator('p').innerText());
  await by('#emb-copy-vectors').click();
  const vectors = JSON.parse(await page.evaluate(() => window.copied));
  assert.equal(vectors.length, sample.length);
  assert(vectors.every(v => v.length === 768 && v.every(Number.isFinite)));
  await by('[data-view="overview"]').click();
  await by('[data-view="embeddings"]').click();
  assert.equal(await results.count(), sample.length - 1);
  await by('#emb-clear').click();
  assert.equal(await query.inputValue(), '');
  assert.equal(await passages.inputValue(), '');
  assert.equal(await results.count(), 0);
  await query.fill('Como renovar um livro?');
  await passages.fill('  \n ');
  assert(await compare.isDisabled());
  await passages.fill(Array(33).fill('x').join('\n'));
  assert(await compare.isDisabled());
  assert.equal(await passages.getAttribute('aria-invalid'), 'true');
  const input = [await query.inputValue(), 'Travel by train.', 'Como renovar um livro?', 'Café & chá', 'Como renovar um livro?'];
  await passages.fill(' ' + input.slice(1).join('\n\n') + ' ');
  for (const size of [128, 256, 512]) {
    await by('#emb-dim').selectOption(String(size));
    assert.equal(await results.count(), 0);
    await passages.press('Control+Enter');
    await results.first().waitFor();
    await verify(input, size);
  }
  await passages.fill('one\ntwo');
  assert.equal(await results.count(), 0);
  assert(await by('#emb-copy').isHidden());
  await by('#emb-dim').selectOption('');
  // Synthetic failures and reversed, non-unit vectors exercise conditions the
  // real engine does not normally produce. No further requests reach the engine.
  let reply = {data:[{index:2,embedding:[-3,0]},{index:0,embedding:[7,0]},{index:1,embedding:[0,4]}]};
  await page.route(endpoint, route => route.fulfill({json:reply, status:reply.error ? 400 : 200}));
  await compare.click();
  await results.first().waitFor();
  assert.deepEqual(await results.locator('strong').allTextContents(), ['0.00000', '-1.00000']);
  for (const invalid of [
    [{index:0,embedding:[1]},{index:1,embedding:[0]},{index:2,embedding:[2]}],
    [{index:0,embedding:[1]},{index:1,embedding:[1]},{index:1,embedding:[2]}],
    [{index:0,embedding:[1]},{index:1,embedding:[1,2]},{index:2,embedding:[2]}],
    []
  ]) {
    reply = {data:invalid};
    await compare.click();
    await by('#emb-error').waitFor();
    assert.match(await by('#emb-error').innerText(), /invalid vectors/);
    assert.equal(await results.count(), 0);
  }
  reply = {error:{message:'Input too long'}};
  await compare.click();
  await by('#emb-error').waitFor();
  assert.equal(await by('#emb-error').innerText(), 'Input too long');
  let finish;
  const paused = new Promise(resolve => { finish = resolve; });
  await page.route(endpoint, async route => { await paused; await route.abort(); });
  const sent = page.waitForRequest(endpoint);
  await compare.click();
  await sent;
  await by('#emb-cancel').click();
  await compare.waitFor();
  finish();
  assert(await compare.isEnabled());
  assert(await by('#emb-error').isHidden());
  assert.equal(await passages.inputValue(), 'one\ntwo');
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch();
  try {
    await check(browser, 1440, 900);
    await check(browser, 390, 844);
    console.log('Embeddings playground passed');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
