import * as THREE from 'three';

// Draw the board artwork once per theme. Keep the fine engraving in texture
// space so camera movement doesn't require a mesh for every pin and trace.
function surface(w: number, h: number, paint: (c: CanvasRenderingContext2D) => void) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  paint(canvas.getContext('2d')!);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

function brushed(c: CanvasRenderingContext2D, colors: string[]) {
  const { width, height } = c.canvas;
  const g = c.createLinearGradient(0, height, width, 0);
  colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color));
  c.fillStyle = g;
  c.fillRect(0, 0, width, height);
  for (let y = 0; y < height; y += 3) {
    c.fillStyle = y % 2 ? '#ffffff0a' : '#0000000d';
    c.fillRect(0, y, width, 1);
  }
}

export function board(day: boolean) {
  return surface(1920, 960, c => {
    brushed(c, day ? ['#b2b5c2', '#f0f0f6', '#c4c6d1'] : ['#191b24', '#383b4b', '#20212c']);
    const etch = day ? '#777a94' : '#73778b';
    const recess = day ? '#aaaebc' : '#11131b';
    c.strokeStyle = etch;
    c.lineWidth = 2;
    c.strokeRect(14, 14, 1892, 932);
    c.globalAlpha = .68;
    // Fan-outs at both ends of the memory bus.
    for (let i = 0; i < 18; i++) {
      const y = 170 + i * 34;
      for (const x of [630, 1280]) {
        c.beginPath();
        c.moveTo(x, y);
        c.lineTo(x + 80, y);
        c.lineTo(x + 117, y + 37);
        c.lineTo(x + 215, y + 37);
        c.stroke();
      }
    }
    for (let i = 0; i < 12; i++) {
      const y = 808 + i * 9;
      c.beginPath();
      c.moveTo(130, y);
      c.lineTo(550 + i * 15, y);
      c.lineTo(608 + i * 15, y - 58);
      c.lineTo(1480 - i * 7, y - 58);
      c.lineTo(1530 - i * 7, y - 8);
      c.lineTo(1800, y - 8);
      c.stroke();
    }
    c.globalAlpha = 1;
    for (const [x, w] of [[60, 654], [815, 553], [1470, 370]]) {
      c.shadowBlur = 30;
      c.shadowOffsetY = 14;
      c.shadowColor = day ? '#15152348' : '#060812dc';
      c.fillStyle = recess;
      c.fillRect(x, 108, w, 744);
      c.shadowBlur = c.shadowOffsetY = 0;
      c.strokeRect(x, 108, w, 744);
      c.strokeRect(x - 8, 100, w + 16, 760);
      c.fillStyle = etch;
      for (let j = 0; j < w - 18; j += 12) c.fillRect(x + j + 8, 61, 6, 20);
    }
    for (const x of [48, 1872]) {
      for (const y of [48, 912]) {
        c.beginPath();
        c.arc(x, y, 14, 0, 2 * Math.PI);
        c.fillStyle = recess;
        c.fill();
        c.stroke();
        c.fillStyle = etch;
        c.fillRect(x - 9, y - 2, 18, 4);
      }
    }
    // Contact pads beneath the reserve and the weight stack.
    for (const x of [96, 1500]) {
      c.fillStyle = day ? '#d4d6df' : '#37394a';
      for (let col = 0; col < (x === 96 ? 18 : 10); col++) {
        for (let row = 0; row < 21; row++) c.fillRect(x + col * 32, 152 + row * 32, 22, 22);
      }
    }
  });
}

export function lid(day: boolean, capacity: string) {
  return surface(768, 896, c => {
    brushed(c, day ? ['#8e94a5', '#eaedf6', '#adb2c4'] : ['#303345', '#60667c', '#353748', '#777f96']);
    const dark = day ? '#797d91' : '#242635';
    const bright = day ? '#ffffff' : '#c1c7de';
    c.lineWidth = 3;
    c.strokeStyle = bright;
    c.strokeRect(6, 6, 756, 884);
    c.strokeStyle = dark;
    c.strokeRect(16, 16, 736, 864);
    for (const side of [32, 590]) {
      for (let i = 0; i < 10; i++) {
        c.fillStyle = dark;
        c.fillRect(side + 15 * i, 34, 7, 828);
        c.fillStyle = bright;
        c.fillRect(side + 15 * i, 34, 2, 828);
      }
    }
    // Engraved brand on the top face, aligned to the viewing side.
    c.fillStyle = day ? '#37394c' : '#e1e4f4';
    c.fill(new Path2D('M258 536V350H307V376C326 352 345 344 370 344C415 344 440 372 440 422V536H387V431C387 401 376 389 354 389C329 389 311 407 311 435V536Z'));
    c.fillStyle = day ? '#5b4cdb' : '#b1a5ff';
    c.beginPath();
    c.arc(489, 511, 29, 0, Math.PI * 2);
    c.fill();
    c.fillStyle = day ? '#34364b' : '#e1e4f4';
    c.font = '600 90px "Segoe UI", sans-serif';
    c.textAlign = 'center';
    c.fillText(capacity, 384, 700, 360);
    for (const y of [55, 830]) {
      c.fillStyle = dark;
      c.fillRect(214, y, 340, 4);
      c.fillStyle = bright;
      c.fillRect(214, y + 4, 340, 2);
    }
  });
}

export function edge(day: boolean) {
  return surface(1536, 96, c => {
    brushed(c, day ? ['#717789', '#a4a9ba', '#696f84'] : ['#11131c', '#292c3a', '#0e1018']);
    c.fillStyle = day ? '#dedfe6' : '#62667a';
    c.fillRect(0, 3, 1536, 3);
    for (let i = 0; i < 96; i++) {
      const major = i % 8 === 0;
      c.fillStyle = major ? day ? '#4031aa' : '#b3abff' : day ? '#5f6272' : '#676a81';
      c.fillRect(7 + i * 16, 15, major ? 5 : 2, major ? 32 : 14);
    }
  });
}

export function floor(day: boolean) {
  return surface(1536, 960, c => {
    c.strokeStyle = day ? '#9094b5' : '#555a72';
    c.lineWidth = 1.2;
    for (let x = 0; x < 1536; x += 48) {
      for (let y = 0; y < 960; y += 48) c.strokeRect(x, y, 48, 48);
    }
    c.globalCompositeOperation = 'destination-in';
    c.translate(768, 480);
    c.scale(1.6, 1);
    const vignette = c.createRadialGradient(0, 0, 140, 0, 0, 480);
    vignette.addColorStop(0, '#0009');
    vignette.addColorStop(.6, '#0004');
    vignette.addColorStop(1, '#0000');
    c.fillStyle = vignette;
    c.fillRect(-480, -480, 960, 960);
    c.globalCompositeOperation = 'source-over';
    c.shadowColor = '#060712';
    c.shadowBlur = 48;
    c.shadowOffsetY = 20;
    c.globalAlpha = day ? .18 : .82;
    c.fillStyle = '#080910';
    c.fillRect(-255, -205, 510, 410);
  });
}

export function hatch() {
  return surface(512, 1024, c => {
    c.fillStyle = '#ffffff12';
    c.fillRect(0, 0, 512, 1024);
    c.strokeStyle = '#ffffffb8';
    c.lineWidth = 7;
    for (let i = -512; i < 1024; i += 48) {
      c.beginPath();
      c.moveTo(0, i);
      c.lineTo(512, i + 512);
      c.stroke();
    }
  });
}
