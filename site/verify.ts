import fs from 'node:fs';
import path from 'node:path';

const SITE_DIR = path.resolve(import.meta.dir);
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

function collectHtml(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectHtml(full, out);
    else if (entry.name.endsWith('.html')) out.push(full);
  }
  return out;
}

const basePath = parseBaseArg();
const htmlFiles = collectHtml(DIST_DIR);
const broken: string[] = [];
const rawMdLinks: string[] = [];
let checkedRefs = 0;

for (const file of htmlFiles) {
  const relFile = path.relative(DIST_DIR, file).replace(/\\/g, '/');
  const isDemo = relFile.startsWith('demos/');
  const html = fs.readFileSync(file, 'utf8');
  const attrRe = /(?:href|src)="([^"]+)"/g;
  let m: RegExpExecArray | null;

  while ((m = attrRe.exec(html)) !== null) {
    const raw = m[1];
    if (
      !raw ||
      raw.startsWith('#') ||
      raw.startsWith('http://') ||
      raw.startsWith('https://') ||
      raw.startsWith('mailto:') ||
      raw.startsWith('data:') ||
      raw.startsWith('javascript:')
    ) {
      continue;
    }

    const noHash = raw.split('#')[0].split('?')[0];
    if (!noHash) continue;

    if (!isDemo && noHash.endsWith('.md')) {
      rawMdLinks.push(`${relFile} -> ${raw}`);
    }

    let diskTarget = '';
    if (noHash.startsWith('/')) {
      if (!noHash.startsWith(basePath)) {
        broken.push(`${relFile} -> ${raw} (missing base prefix ${basePath})`);
        continue;
      }
      const sub = noHash.slice(basePath.length);
      diskTarget = path.join(DIST_DIR, sub);
    } else {
      diskTarget = path.resolve(path.dirname(file), noHash);
    }

    checkedRefs += 1;
    const existsExact = fs.existsSync(diskTarget) && fs.statSync(diskTarget).isFile();
    const existsIndex = fs.existsSync(path.join(diskTarget, 'index.html'));
    if (!existsExact && !existsIndex) {
      broken.push(`${relFile} -> ${raw} (missing ${path.relative(DIST_DIR, diskTarget)})`);
    }
  }
}

// Verify search-index.json
const searchIndexPath = path.join(DIST_DIR, 'search-index.json');
let searchCount = 0;
if (!fs.existsSync(searchIndexPath)) {
  broken.push('search-index.json missing');
} else {
  const parsed = JSON.parse(fs.readFileSync(searchIndexPath, 'utf8'));
  searchCount = Array.isArray(parsed) ? parsed.length : 0;
  if (searchCount === 0) broken.push('search-index.json empty');
}

// Verify og-image.png
const ogImagePath = path.join(DIST_DIR, 'og-image.png');
if (!fs.existsSync(ogImagePath) || fs.statSync(ogImagePath).size === 0) {
  broken.push('og-image.png missing or empty');
}

console.log(`Verified ${htmlFiles.length} HTML files, ${checkedRefs} internal links/assets, ${searchCount} search records.`);
if (rawMdLinks.length > 0) {
  console.error(`Raw .md links found (${rawMdLinks.length}):`);
  rawMdLinks.slice(0, 20).forEach((x) => console.error(`  ${x}`));
}
if (broken.length > 0) {
  console.error(`Broken links/assets found (${broken.length}):`);
  broken.slice(0, 40).forEach((x) => console.error(`  ${x}`));
  process.exit(1);
}
if (rawMdLinks.length > 0) {
  process.exit(1);
}
console.log('PASS: zero broken links, zero missing assets, zero raw .md links.');
