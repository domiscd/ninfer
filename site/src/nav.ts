export interface NavItem {
  title: string;
  /** Output route relative to site root, always trailing slash except index */
  route: string;
  /** Source markdown path relative to repo root */
  source: string;
  /** Optional external/non-doc link flag */
  href?: string;
}

export interface NavGroup {
  title: string;
  description: string;
  items: NavItem[];
}

export const DOC_GROUPS: NavGroup[] = [
  {
    title: 'Start here',
    description: 'Build on Windows or Linux, download a v3 artifact, and start serving.',
    items: [
      { title: 'Overview', route: 'docs/overview/', source: 'README.md' },
      { title: 'Documentation index', route: 'docs/', source: 'docs/README.md' },
      { title: 'Windows app', route: 'docs/windows-app/', source: 'docs/windows-app.md' },
      { title: 'Startup configuration', route: 'docs/startup-configuration/', source: 'docs/startup-configuration.md' },
      { title: 'CLI', route: 'docs/cli/', source: 'docs/cli.md' },
    ],
  },
  {
    title: 'Serving and workflows',
    description: 'HTTP APIs, conversion recipes, perplexity checks, and arcade guides.',
    items: [
      { title: 'HTTP serving', route: 'docs/serving/', source: 'docs/serving.md' },
      { title: 'Weight conversion', route: 'docs/weight-conversion/', source: 'docs/weight-conversion.md' },
      { title: 'Perplexity', route: 'docs/perplexity/', source: 'docs/perplexity.md' },
      { title: 'Decision arcade', route: 'docs/decision-arcade/', source: 'docs/decision-arcade.md' },
      { title: 'Tetris demo guide', route: 'docs/tetris-demo/', source: 'docs/tetris-demo.md' },
    ],
  },
  {
    title: 'Performance and benchmarks',
    description: 'Measured RTX 5090, RTX PRO 6000, and DGX Spark runs with reproduction commands.',
    items: [
      { title: 'Serving performance', route: 'docs/performance/', source: 'docs/performance.md' },
      { title: 'RTX PRO 6000 records', route: 'docs/performance/rtx-pro-6000/', source: 'docs/performance/rtx-pro-6000.md' },
      { title: 'Muse Glimmer 1.5', route: 'docs/performance/muse-glimmer/', source: 'docs/performance/muse-glimmer.md' },
      { title: 'Inkling-2-Mini', route: 'docs/performance/inkling2-mini/', source: 'docs/performance/inkling2-mini.md' },
      { title: 'Qwen3.8-Flash-Next', route: 'docs/performance/qwen3.8-flash-next/', source: 'docs/performance/qwen3.8-flash-next.md' },
      { title: 'Qwen3.8-27B', route: 'docs/performance/qwen3.8-27b/', source: 'docs/performance/qwen3.8-27b.md' },
      { title: 'Qwen3.6-35B-A3B', route: 'docs/performance/qwen3.6-35b-a3b/', source: 'docs/performance/qwen3.6-35b-a3b.md' },
      { title: 'Qwen3.6-27B', route: 'docs/performance/qwen3.6-27b/', source: 'docs/performance/qwen3.6-27b.md' },
      { title: 'Methodology', route: 'docs/performance/methodology/', source: 'docs/performance/methodology.md' },
    ],
  },
  {
    title: 'Core and runtime',
    description: 'Ownership boundaries, scheduling, concurrency, and observability.',
    items: [
      { title: 'Engine architecture', route: 'docs/maintainer/engine-architecture/', source: 'docs/maintainer/engine-architecture.md' },
      { title: 'Build system', route: 'docs/maintainer/build-system/', source: 'docs/maintainer/build-system.md' },
      { title: 'Frontend', route: 'docs/maintainer/frontend/', source: 'docs/maintainer/frontend.md' },
      { title: 'Weights and loading', route: 'docs/maintainer/weights-and-loading/', source: 'docs/maintainer/weights-and-loading.md' },
      { title: 'Concurrent execution', route: 'docs/maintainer/concurrent-execution/', source: 'docs/maintainer/concurrent-execution.md' },
      { title: 'Distributed execution', route: 'docs/maintainer/distributed-execution/', source: 'docs/maintainer/distributed-execution.md' },
      { title: 'Resource scheduling and cache', route: 'docs/maintainer/resource-scheduling-and-context-cache/', source: 'docs/maintainer/resource-scheduling-and-context-cache.md' },
      { title: 'Operational logging', route: 'docs/maintainer/observability/', source: 'docs/maintainer/observability.md' },
    ],
  },
  {
    title: 'Models and artifacts',
    description: 'v3 container framing, numeric formats, layouts, and native architectures.',
    items: [
      { title: 'Artifact container', route: 'docs/maintainer/artifact-container/', source: 'docs/maintainer/artifact-container.md' },
      { title: 'Numeric formats', route: 'docs/maintainer/tensor-formats/', source: 'docs/maintainer/tensor-formats.md' },
      { title: 'Storage layouts', route: 'docs/maintainer/storage-layouts/', source: 'docs/maintainer/storage-layouts.md' },
      { title: 'Qwen3.5 model', route: 'docs/maintainer/qwen3_5-model/', source: 'docs/maintainer/qwen3_5-model.md' },
      { title: 'Qwen4Exp model and weights', route: 'docs/maintainer/qwen4_exp-model/', source: 'docs/maintainer/qwen4_exp-model.md' },
      { title: 'Qwen4Exp execution and state', route: 'docs/maintainer/qwen4_exp-execution/', source: 'docs/maintainer/qwen4_exp-execution.md' },
      { title: 'Qwen3.8-Flash-Next artifact', route: 'docs/maintainer/qwen3.8-flash-next-artifact/', source: 'docs/maintainer/qwen3.8-flash-next-artifact.md' },
      { title: 'Muse Glimmer 1.5', route: 'docs/maintainer/muse-glimmer/', source: 'docs/maintainer/muse-glimmer.md' },
      { title: 'Inkling-2-Mini', route: 'docs/maintainer/inkling2-model/', source: 'docs/maintainer/inkling2-model.md' },
      { title: 'GLM5Next model semantics', route: 'docs/maintainer/glm5next-model/', source: 'docs/maintainer/glm5next-model.md' },
      { title: 'GLM5Next quantization', route: 'docs/maintainer/glm5next-quantization/', source: 'docs/maintainer/glm5next-quantization.md' },
    ],
  },
  {
    title: 'Decoding and KV cache',
    description: 'Paged KV store, speculative execution, DFlash2, and constrained decoding.',
    items: [
      { title: 'Speculative decoding', route: 'docs/maintainer/speculative-decoding/', source: 'docs/maintainer/speculative-decoding.md' },
      { title: 'DFlash and DFlash2', route: 'docs/maintainer/dflash/', source: 'docs/maintainer/dflash.md' },
      { title: 'Constrained decoding', route: 'docs/maintainer/constrained-decoding/', source: 'docs/maintainer/constrained-decoding.md' },
      { title: 'Paged KV context store', route: 'docs/maintainer/paged-kv-cache/', source: 'docs/maintainer/paged-kv-cache.md' },
      { title: 'Context management', route: 'docs/maintainer/context-management/', source: 'docs/maintainer/context-management.md' },
      { title: 'Expert weight cache', route: 'docs/maintainer/expert-weight-cache/', source: 'docs/maintainer/expert-weight-cache.md' },
      { title: 'ReplaySSM GDN', route: 'docs/maintainer/replayssm-gdn/', source: 'docs/maintainer/replayssm-gdn.md' },
    ],
  },
  {
    title: 'Ops and fork status',
    description: 'Op qualification, linear tuning, upstream sync ledger, and open checklist.',
    items: [
      { title: 'Op development', route: 'docs/maintainer/op-development/', source: 'docs/maintainer/op-development.md' },
      { title: 'Linear tuning', route: 'docs/maintainer/linear-tuning/', source: 'docs/maintainer/linear-tuning.md' },
      { title: 'Upstream ports', route: 'docs/maintainer/upstream-ports/', source: 'docs/maintainer/upstream-ports.md' },
      { title: 'Open issue checklist', route: 'docs/issue-checklist/', source: 'docs/issue-checklist.md' },
    ],
  },
];

export const ALL_DOCS: NavItem[] = DOC_GROUPS.flatMap((group) => group.items);

export const SOURCE_TO_ROUTE = new Map<string, string>(
  ALL_DOCS.map((item) => [item.source.replace(/\\/g, '/'), item.route]),
);

export const GROUP_BY_SOURCE = new Map<string, string>();
for (const group of DOC_GROUPS) {
  for (const item of group.items) {
    GROUP_BY_SOURCE.set(item.source.replace(/\\/g, '/'), group.title);
  }
}

export const DEMO_FILES = [
  { file: 'arena-demo.html', game: true, name: 'Arena Duel', desc: 'Read the windup. Parry the strike. Land a counter before time runs out.' },
  { file: 'tetris-demo.html', game: true, name: 'Tetris', desc: 'Find a landing for each piece before the stack reaches the ceiling.' },
  { file: 'chess-demo.html', game: true, name: 'Chess', desc: 'Play against the model or give it a checkmate puzzle.' },
  { file: 'kitchen-demo.html', game: true, name: 'Kitchen Rush', desc: 'Keep two chefs busy and get each order out while it’s hot.' },
  { file: 'beacon-demo.html', game: true, name: 'Beacon Runner', desc: 'Steer by sight alone. Can the model find the beacon with a delayed camera?' },
  { file: 'rubiks-demo.html', game: true, name: 'Cube', desc: 'Scramble the cube and see how close the model gets to the shortest solution.' },
  { file: 'decide-demo.html', game: false, name: 'Decision analyzer', desc: 'Ask four questions about one support ticket and inspect the model’s scores.' },
  { file: 'dual-purpose.html', game: false, name: 'Dual-purpose decode', desc: 'Move the threshold to see when the model should write a full reply.' },
  { file: 'box-demo.html', game: false, name: 'Box Finder', desc: 'Give the model a picture and ask it to draw a box around an object.' },
];
