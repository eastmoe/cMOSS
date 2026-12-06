// Subtle pointer-driven specular rim highlights & optical edge displacement map
// Honors prefers-reduced-motion automatically.

export function initGlassPhysics() {
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  if (reducedMotion.matches) return;

  // 1. Generate subtle convex rim displacement map for SVG #lg-refract if needed
  try {
    const dispImg = document.getElementById('lg-disp-img');
    if (dispImg) {
      const size = 64;
      const canvas = document.createElement('canvas');
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const img = ctx.createImageData(size, size);
        const d = img.data;
        for (let y = 0; y < size; y++) {
          for (let x = 0; x < size; x++) {
            const nx = (x / (size - 1)) * 2 - 1;
            const ny = (y / (size - 1)) * 2 - 1;
            const edge = Math.max(Math.abs(nx), Math.abs(ny));
            const bend = edge > 0.72 ? ((edge - 0.72) / 0.28) : 0;
            const idx = (y * size + x) * 4;
            d[idx] = Math.round(128 + nx * bend * 46);
            d[idx + 1] = Math.round(128 + ny * bend * 46);
            d[idx + 2] = 128;
            d[idx + 3] = 255;
          }
        }
        ctx.putImageData(img, 0, 0);
        dispImg.setAttribute('href', canvas.toDataURL('image/png'));
      }
    }
  } catch {
    // Graceful fallback if canvas/SVG is restricted
  }

  // 2. Pointer-tracked specular highlight on floating Liquid Glass surfaces
  const targets = document.querySelectorAll('.lg-regular');
  for (const el of targets) {
    el.addEventListener('pointermove', (ev) => {
      if (reducedMotion.matches) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const x = ((ev.clientX - rect.left) / rect.width) * 100;
      const y = ((ev.clientY - rect.top) / rect.height) * 100;
      el.style.setProperty('--spec-x', `${x.toFixed(1)}%`);
      el.style.setProperty('--spec-y', `${y.toFixed(1)}%`);
      el.style.setProperty('--spec-alpha', '1');
    }, { passive: true });

    el.addEventListener('pointerleave', () => {
      el.style.setProperty('--spec-alpha', '0');
    }, { passive: true });
  }
}
