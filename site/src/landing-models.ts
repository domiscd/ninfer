type Metric = [label: string, value: string, series?: 'gen' | 'read'];

export const capacity = { 'RTX 5090': '32 GB', 'RTX PRO 6000': '96 GB' };

interface Benchmark {
  name: string;
  gpu: keyof typeof capacity;
  platform?: string;
  mode: string;
  format: string;
  result: string;
  workload: string;
  report: string;
}

export interface Preset extends Benchmark {
  tab: string;
  context: string;
  weights: string;
  cache: string;
  reserve: string;
  metrics: [Metric, Metric, Metric, Metric];
  // Drawing proportions only. Never use geometry to infer a memory reading.
  diagram: { stack: number; vision?: boolean; columns: number; read: number };
}

const geforce: Preset[] = [
  {
    name: 'Qwen4-35B-A3B', tab: 'Qwen4-35B-A3B',
    gpu: 'RTX 5090', platform: 'Windows', mode: 'MTP K2', context: '131K context',
    format: 'NVFP4 MoE · FP8 KV', result: '329.4 tok/s', workload: 'Cached follow-up',
    report: 'performance/#qwen4-35b-a3b-on-windows-rtx-5090',
    weights: 'NVFP4 · Disk PLE', cache: 'FP8 · 2 GiB context', reserve: '3 GiB for Windows',
    metrics: [
      ['Cached decode', '329.4 tok/s', 'gen'], ['Cold prefill', '13,488 tok/s', 'read'],
      ['Cached first text', '93 ms'], ['Dedicated VRAM', '24.51 GiB'],
    ],
    diagram: { stack: 1, columns: 36, read: 14 },
  },
  {
    name: 'Qwen3.8-27B', tab: 'Qwen3.8-27B',
    gpu: 'RTX 5090', mode: 'MTP K3', context: '131K context',
    format: 'NVFP4 dense · FP8 KV', result: '205.3 tok/s', workload: 'Mean code decode · 15 samples',
    report: 'performance/qwen3.8-27b/#mtp3-cross-scenario-decode-1',
    weights: '19.73 GiB · NVFP4', cache: 'FP8 · 131,072 tokens', reserve: 'Configurable in Supervisor',
    metrics: [
      ['Code decode', '205.3 tok/s', 'gen'], ['Story decode', '132.6 tok/s', 'gen'],
      ['Translation', '202.9 tok/s'], ['Structured', '231.7 tok/s'],
    ],
    diagram: { stack: .94, columns: 32, read: 11 },
  },
  {
    name: 'Qwen3.6-35B-A3B', tab: 'Qwen3.6-35B',
    gpu: 'RTX 5090', mode: 'MTP K3', context: '262K context',
    format: 'Groupwise INT · INT8 KV', result: '677.2 tok/s', workload: 'Mean code decode · 15 samples',
    report: 'performance/qwen3.6-35b-a3b/#cross-scenario-decode',
    weights: 'Groupwise INT', cache: 'INT8 · 262,144 tokens', reserve: 'Configurable in Supervisor',
    metrics: [
      ['Code decode', '677.2 tok/s', 'gen'], ['Story decode', '465.2 tok/s', 'gen'],
      ['Translation', '659.0 tok/s'], ['Structured', '779.6 tok/s'],
    ],
    diagram: { stack: .8, columns: 40, read: 17 },
  },
  {
    name: 'Inkling-2-Mini', tab: 'Inkling-2-Mini',
    gpu: 'RTX 5090', mode: 'DSpark K7', context: '131K context',
    format: 'NVFP4_MUL · MXFP8', result: '352.0 tok/s', workload: 'Fixed corpus · 1 request at a time',
    report: 'performance/inkling2-mini/#corpus-makespan',
    weights: '18.27 GiB · DSpark', cache: 'FP8 + BF16', reserve: 'Configurable in Supervisor',
    metrics: [
      ['Corpus · 1 lane', '352.0 tok/s', 'gen'], ['Corpus · 8 lanes', '1,224.5 tok/s', 'gen'],
      ['Requests per run', '75'], ['Resident weights', '18.27 GiB'],
    ],
    diagram: { stack: .87, columns: 28, read: 12 },
  },
];

const workstation: Preset[] = [
  {
    name: 'Qwen4-35B-A3B', tab: 'Qwen4-35B-A3B',
    gpu: 'RTX PRO 6000', platform: 'Windows', mode: 'MTP K2', context: '8K context',
    format: 'NVFP4 MoE · FP8 KV', result: '264.1 tok/s', workload: 'Full head · 8 runs, harmonic mean',
    report: 'performance/rtx-pro-6000/#qwen4-35b-a3b-runtime-mtp-shortlist',
    weights: 'NVFP4 · Resident PLE', cache: 'FP8 · 4 GiB context', reserve: '8 GiB for Windows',
    metrics: [
      ['Mean decode', '264.1 tok/s', 'gen'], ['Draft acceptance', '58.2%'],
      ['Device context', '4 GiB'], ['Host cache', '512 MiB'],
    ],
    diagram: { stack: 1.2, columns: 21, read: 7 },
  },
  {
    name: 'Qwen3.8-27B', tab: 'Qwen3.8-27B',
    gpu: 'RTX PRO 6000', platform: 'Windows', mode: 'MTP K5', context: 'FP8 KV',
    format: 'NVFP4 dense · FP8 KV', result: '228.3 tok/s', workload: 'Turn 2 with prefix reuse',
    report: 'performance/rtx-pro-6000/#phase-1-qwen38-27b-qwen35-dense',
    weights: 'Dense NVFP4', cache: 'FP8 · Prefix reuse', reserve: 'Configurable in Supervisor',
    metrics: [
      ['Turn 1 decode', '201.4 tok/s', 'gen'], ['Turn 2 decode', '228.3 tok/s', 'gen'],
      ['System One', '264 ms'], ['Concurrency limit', '8 requests'],
    ],
    diagram: { stack: .92, columns: 31, read: 11 },
  },
  {
    name: 'Muse Glimmer 1.5 30B', tab: 'Muse Glimmer 1.5',
    gpu: 'RTX PRO 6000', platform: 'Windows', mode: 'DFlash2 K7', context: '4K context',
    format: 'NVFP4 · BF16 KV', result: '108.76 to 449.25 tok/s', workload: 'Medians across four prompts',
    report: 'performance/muse-glimmer/#single-request-decode',
    weights: '16.3 GiB · Vision off', cache: 'BF16 · 1 GiB pool', reserve: '8 GiB for Windows',
    metrics: [
      ['Prose decode', '108.76 tok/s', 'gen'], ['Counting decode', '449.25 tok/s', 'gen'],
      ['Target only', '68.62 to 71.44 tok/s'], ['Output limit', '160 tokens'],
    ],
    diagram: { stack: .84, columns: 24, read: 8 },
  },
  {
    name: 'LightOnOCR-3-0.8B', tab: 'LightOnOCR-3',
    gpu: 'RTX PRO 6000', platform: 'Windows', mode: '12 lanes', context: 'BF16 KV',
    format: 'BF16 · Image OCR', result: '3,144 tok/s', workload: 'Total across 12 clients',
    report: 'performance/#lightonocr-3-08b-on-rtx-pro-6000-blackwell',
    weights: 'BF16 · Vision encoder', cache: 'BF16 · 12 lanes', reserve: 'Configurable in Supervisor',
    metrics: [
      ['12 clients · output', '3,144 tok/s', 'gen'], ['12 clients · pages', '2.69 pages/s'],
      ['12 clients · first text', '300 ms'], ['1 client · first text', '115 ms'],
    ],
    diagram: { stack: .36, vision: true, columns: 42, read: 26 },
  },
];

export const devices = [geforce, workstation].map(presets => {
  const { gpu } = presets[0];
  return { gpu, capacity: capacity[gpu], presets };
});

export const benchmarks: Benchmark[] = [
  ...devices.flatMap(d => d.presets),
  {
    name: 'Qwen3.8-Flash-Next', gpu: 'RTX PRO 6000', platform: 'Linux · Server Edition',
    mode: 'BF16 lm_head', format: 'Hybrid MoE · NVFP4 experts',
    result: '1,521.4 GB/s', workload: 'Linear kernel only · T=4',
    report: 'performance/rtx-pro-6000/#phase-2-qwen38-flash-next-qwen4exp-hybrid-moe-colab-g4',
  },
];
