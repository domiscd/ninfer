import * as THREE from 'three';
import { capacity, type Preset } from '../landing-models';
import * as artwork from './plinth-materials';

async function createRenderer(canvas: HTMLCanvasElement) {
  const options = { canvas, antialias: true, alpha: true };
  if ('gpu' in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        const gpu = await import('three/webgpu');
        const tsl = await import('three/tsl');
        const renderer = new gpu.WebGPURenderer(options);
        await renderer.init();
        const accent = tsl.uniform(new THREE.Color());
        const time = tsl.uniform(0);
        const uv = tsl.uv();
        const coord = uv.x.mul(10).add(uv.y.mul(20)).add(time.mul(.18));
        const stripe = tsl.smoothstep(.66, .78, tsl.fract(coord))
          .sub(tsl.smoothstep(.9, 1, tsl.fract(coord)));
        const top = new gpu.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
        top.colorNode = accent;
        top.opacityNode = tsl.mix(.08, .75, stripe);
        return {
          renderer, top, backend: 'webgpu',
          setAccent: (color: THREE.Color) => accent.value.copy(color),
          animate: (t: number) => { time.value = t; },
        };
      }
    } catch {
      // WebGPU may be present but unavailable to this page. Try WebGL2.
    }
  }
  const context = canvas.getContext('webgl2', { antialias: true, alpha: true });
  if (!context) return null;
  const renderer = new THREE.WebGLRenderer({ ...options, context });
  const map = artwork.hatch();
  map.wrapT = THREE.RepeatWrapping;
  const top = new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false });
  return {
    renderer, top, backend: 'webgl2',
    setAccent: (color: THREE.Color) => top.color.copy(color),
    animate: (t: number) => { map.offset.y = t * .009; },
  };
}

function material(color: string, opacity = 1) {
  return new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, depthWrite: opacity === 1, opacity });
}

function block(width: number, height: number, depth: number, side: THREE.Material, top?: THREE.Material) {
  const geometry = new THREE.BoxGeometry(width, height, depth);
  return new THREE.Mesh(geometry, top ? [side, side, top, side, side, side] : side);
}

function outline(mesh: THREE.Mesh, line: THREE.LineBasicMaterial) {
  mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry), line));
}

// Each cache column has a bright cap and vertical falloff, batched in one draw.
function cacheGrid() {
  const geometry = new THREE.BoxGeometry(.36, 1, .64);
  const { normal, position } = geometry.attributes;
  const colors = [];
  for (let i = 0; i < position.count; i++) {
    const intensity = normal.getY(i) > 0 ? 1.25
      : (normal.getX(i) ? .53 : .8) * (position.getY(i) > 0 ? 1 : .24);
    colors.push(intensity, intensity, intensity);
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const grid = new THREE.InstancedMesh(geometry, new THREE.MeshBasicMaterial({ vertexColors: true }), 48);
  grid.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  // The animated tips can extend beyond the first frame's bounds.
  grid.boundingSphere = new THREE.Sphere(new THREE.Vector3(.8, 1, 0), 4);
  return grid;
}

export async function initPlinthScene(wrap: HTMLElement, inspect: (text: string) => void) {
  const canvas = wrap.querySelector('canvas')!;
  const device = await createRenderer(canvas);
  if (!device) return null;
  const { renderer, setAccent, animate, backend } = device;
  const compact = matchMedia('(max-width: 800px)');
  const scene = new THREE.Scene();
  const root = new THREE.Group();
  scene.add(root);
  const camera = new THREE.OrthographicCamera(-8, 8, 4, -4, .1, 80);
  camera.position.set(8.6, 7.8, 15.8);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();

  const floor = material('#fff', .99);
  const board = material('#fff');
  const edge = material('#fff');
  const lid = material('#fff');
  const graphite = material('#252737');
  const silver = material('#999fb8');
  const spacer = material('#11131f');
  const violet = material('#9b91ff');
  const glass = material('#9b91ff', .15);
  const rim = new THREE.LineBasicMaterial();
  const reserveRim = new THREE.LineBasicMaterial({ transparent: true, opacity: .9 });
  const reading = new THREE.Color();
  const generating = new THREE.Color();
  const empty = new THREE.Color();
  let active: Preset;

  function repaintLid() {
    lid.map?.dispose();
    lid.map = artwork.lid(document.documentElement.dataset.theme === 'day', capacity[active.gpu]);
    lid.needsUpdate = true;
  }

  function repaint() {
    const day = document.documentElement.dataset.theme === 'day';
    const style = getComputedStyle(wrap);
    const token = (name: string) => style.getPropertyValue(`--s-${name}`).trim();
    for (const [mat, paint] of [[floor, artwork.floor], [board, artwork.board], [edge, artwork.edge]] as const) {
      mat.map?.dispose();
      mat.map = paint(day);
      mat.needsUpdate = true;
    }
    if (active) repaintLid();
    graphite.color.set(day ? '#858a9e' : '#292b3b');
    spacer.color.set(day ? '#54596c' : '#0e101b');
    silver.color.set(day ? '#f0f2ff' : '#a0a6be');
    rim.color.set(day ? '#74798d' : '#71758a');
    violet.color.set(token('accent'));
    glass.color.copy(violet.color);
    reserveRim.color.copy(violet.color);
    setAccent(violet.color);
    reading.set(token('read'));
    generating.set(token('gen'));
    empty.set(day ? '#c2c5d4' : '#414459');
  }
  repaint();

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(22, 13.75), floor);
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -.45;
  const base = block(12, .34, 6, edge, board);
  base.position.y = -.17;
  outline(base, rim);
  const foot = block(11.86, .11, 5.87, spacer);
  foot.position.y = -.395;
  root.add(ground, base, foot);

  // A stack of separate plates, capped by the speculative or vision module.
  const plates = Array.from({ length: 5 }, (_, i) => {
    const plate = block(3.92, 1, 4.53, graphite, silver);
    plate.position.x = -3.58;
    const seam = block(3.84, .16, 4.45, i === 2 ? violet : spacer);
    seam.position.y = -.56;
    plate.add(seam);
    outline(plate, rim);
    root.add(plate);
    return plate;
  });
  const cover = block(3.78, .28, 4.4, graphite, lid);
  cover.position.x = -3.58;
  outline(cover, rim);
  const die = block(3.62, .07, 4.24, violet);
  die.position.x = -3.58;
  root.add(cover, die);
  const cache = cacheGrid();
  root.add(cache);
  const reserve = block(2.18, 1, 4.5, glass, device.top);
  reserve.position.x = 4.34;
  outline(reserve, reserveRim);
  root.add(reserve);

  const leaders = ['weights', 'cache', 'reserve'].map(part => ({
    label: wrap.querySelector<HTMLElement>(`.plinth-label-${part}`)!,
    line: wrap.querySelector<SVGPolylineElement>(`.leader-${part} polyline`)!,
    dot: wrap.querySelector<SVGCircleElement>(`.leader-${part} circle`)!,
    point: new THREE.Vector3(),
  }));

  let paused = false, reduced = false, exploded = false;
  let stack = 1, lift = 0, time = 0;
  let width = 1, height = 1;
  let yaw = 0, pitch = 0, targetYaw = 0, targetPitch = 0;
  let drag: { x: number; y: number; id: number } | undefined;
  let visible = true, frame = 0, last = 0;
  const heights = new Float32Array(48);
  const instance = new THREE.Matrix4();
  const view = new THREE.Matrix4();
  const point = new THREE.Vector3();
  const bounds = new THREE.Box3();

  // Fit the actual projected silhouette, including the lifted lid. Using a
  // fixed frustum here used to cut off the front corner and both mobile edges.
  function frameBoard() {
    root.rotation.set(pitch, yaw, 0);
    root.updateMatrixWorld();
    view.multiplyMatrices(camera.matrixWorldInverse, root.matrixWorld);
    bounds.makeEmpty();
    function include(x: number, y: number, w: number, d: number) {
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
        bounds.expandByPoint(point.set(x + sx * w, y, sz * d).applyMatrix4(view));
      }
    }
    include(0, -.45, 6, 3);
    include(0, 0, 6, 3);
    include(-3.58, cover.position.y + .14, 1.89, 2.2);
    include(.8, 1.65 + cache.position.y, 1.7, 2.25);
    include(4.34, reserve.position.y + reserve.scale.y / 2, 1.09, 2.25);
    const narrow = compact.matches;
    const top = narrow ? Math.max(leaders[0].label.offsetHeight, leaders[2].label.offsetHeight) + 27 : width < 900 ? 40 : 20;
    const bottom = narrow ? leaders[1].label.offsetHeight + 22 : 18;
    const scale = Math.max(
      (bounds.max.x - bounds.min.x) / (width * (narrow ? .97 : .91)),
      (bounds.max.y - bounds.min.y) / Math.max(1, height - top - bottom),
    );
    const midY = (bounds.min.y + bounds.max.y + (top - bottom) * scale) / 2;
    camera.left = -width * scale / 2;
    camera.right = -camera.left;
    camera.top = midY + height * scale / 2;
    camera.bottom = midY - height * scale / 2;
    camera.updateProjectionMatrix();
  }

  function drawLeaders() {
    const narrow = compact.matches;
    for (const [i, { label, line, dot, point: anchor }] of leaders.entries()) {
      point.copy(anchor).applyMatrix4(root.matrixWorld).project(camera);
      const x = Math.round((point.x + 1) * width / 2);
      const y = Math.round((1 - point.y) * height / 2);
      let lx = label.offsetLeft + (i === 2 ? -12 : label.offsetWidth + 12);
      let ly = label.offsetTop + 12;
      let elbow = `${Math.round((lx + x) / 2)},${ly}`;
      if (narrow || (i === 0 && lx >= x - 20) || (i === 2 && lx <= x + 20)) {
        lx = i === 2 ? width - 36 : i === 1 ? Math.min(x, 130) : 36;
        ly = i === 1 ? label.offsetTop - 6 : label.offsetTop + label.offsetHeight + 6;
        elbow = `${lx},${Math.round((ly + y) / 2)}`;
      }
      const points = `${lx},${ly} ${elbow} ${x},${y}`;
      if (points !== line.getAttribute('points')) {
        line.setAttribute('points', points);
        dot.setAttribute('cx', String(x));
        dot.setAttribute('cy', String(y));
      }
    }
  }

  function arrange(ease: number) {
    const { diagram } = active;
    stack += (diagram.stack - stack) * ease;
    lift += (Number(exploded) - lift) * ease;
    yaw += (targetYaw - yaw) * ease;
    pitch += (targetPitch - pitch) * ease;
    const stride = .24 * stack + lift * .23;
    for (const [i, plate] of plates.entries()) {
      plate.scale.y = .19 * stack;
      plate.position.y = .15 * stack + i * stride + .3 * lift;
    }
    die.position.y = plates[4].position.y + .1 * stack + .045 + lift * .3;
    cover.position.y = die.position.y + .18 + lift * .24;
    cache.position.y = .02 + lift * .84;
    reserve.scale.y = active.gpu === 'RTX 5090' ? .88 : 1.14;
    reserve.position.y = reserve.scale.y * .5 + .02 + lift * .68;
    leaders[0].point.set(-4.9, cover.position.y + .14, -.7);
    leaders[2].point.set(4.34, reserve.position.y + reserve.scale.y / 2, -.9);
    for (let i = 0; i < heights.length; i++) {
      const col = i % 8, row = Math.floor(i / 8);
      const wave = Math.sin(time * 2.15 - col * .83 - row * .62);
      const used = i < diagram.columns;
      const read = used && (7 - col) * 6 + row < diagram.read;
      const h = used ? 1.35 - row * .15 + wave * .26 : .09;
      heights[i] += (h - heights[i]) * ease;
      const x = .8 + (col - 3.5) * .42, z = (row - 2.5) * .745;
      instance.makeScale(1, heights[i], 1).setPosition(x, heights[i] * .5, z);
      cache.setMatrixAt(i, instance);
      cache.setColorAt(i, used ? read ? reading : generating : empty);
      if (i === 17) leaders[1].point.set(x, cache.position.y + heights[i], z);
    }
    cache.instanceMatrix.needsUpdate = true;
    cache.instanceColor!.needsUpdate = true;
    animate(time);
  }

  function requestFrame() {
    if (visible && !frame && active) frame = requestAnimationFrame(draw);
  }
  function draw(now: number) {
    frame = 0;
    const dt = Math.min(.05, (now - last) / 1000);
    const instant = !last || paused || reduced;
    last = now;
    if (!paused) time += dt;
    arrange(instant ? 1 : 1 - Math.exp(-10 * dt));
    frameBoard();
    renderer.render(scene, camera);
    drawLeaders();
    if (!canvas.dataset.ready) {
      canvas.dataset.backend = backend;
      canvas.dataset.ready = 'true';
    }
    if (!paused) requestFrame();
  }

  const resize = new ResizeObserver(() => {
    width = Math.max(1, wrap.clientWidth);
    height = Math.max(1, wrap.clientHeight);
    renderer.setPixelRatio(Math.min(2, Math.max(1.25, devicePixelRatio)));
    renderer.setSize(width, height, false);
    requestFrame();
  });
  resize.observe(wrap);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) requestFrame();
  }).observe(wrap);
  window.addEventListener('ninfer:theme', () => { repaint(); requestFrame(); });

  const ray = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const parts = [base, ...plates, die, cover, cache, reserve];
  function inspectAt(event: PointerEvent) {
    const rect = wrap.getBoundingClientRect();
    pointer.set(2 * (event.clientX - rect.left) / width - 1, 1 - 2 * (event.clientY - rect.top) / height);
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObjects(parts, false)[0];
    if (!hit) return inspect('');
    if (hit.object === base) return inspect(`${active.gpu} · ${capacity[active.gpu]}`);
    if (hit.object === reserve) return inspect('VRAM kept available for the desktop');
    if (hit.object === cache) return inspect('Cached keys and values for the current context');
    if (hit.object === cover || hit.object === die) {
      return inspect(active.diagram.vision ? 'Vision encoder' : `Speculative decoding · ${active.mode}`);
    }
    inspect(`Model weights · ${active.weights}`);
  }
  wrap.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !event.isPrimary) return;
    drag = { x: event.clientX, y: event.clientY, id: event.pointerId };
    wrap.setPointerCapture(event.pointerId);
    inspectAt(event);
  });
  wrap.addEventListener('pointermove', event => {
    if (drag && drag.id === event.pointerId) {
      targetYaw = THREE.MathUtils.clamp((event.clientX - drag.x) / width * 1.5, -.48, .48);
      targetPitch = THREE.MathUtils.clamp((event.clientY - drag.y) / height * .6, -.18, .25);
    } else {
      inspectAt(event);
      if (reduced || paused) return;
      targetYaw = pointer.x * .06;
      targetPitch = -pointer.y * .03;
    }
    requestFrame();
  });
  function resetView() {
    drag = undefined;
    targetYaw = targetPitch = 0;
    inspect('');
    requestFrame();
  }
  wrap.addEventListener('lostpointercapture', resetView);
  wrap.addEventListener('pointerleave', () => { if (!drag) resetView(); });

  return {
    update(preset: Preset, hold: boolean, separate: boolean, reduceMotion: boolean) {
      const deviceChanged = active?.gpu !== preset.gpu;
      active = preset;
      if (deviceChanged) repaintLid();
      paused = hold;
      reduced = reduceMotion;
      exploded = separate;
      requestFrame();
    },
  };
}
