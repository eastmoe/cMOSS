// Centralized reactive state for cMOSS WebUI

export function alignResolution32(v) {
  const num = Number.isFinite(Number(v)) ? Number(v) : 1024;
  const rounded = Math.round(num / 32) * 32;
  return Math.max(512, Math.min(4096, rounded));
}

export const PRESET_RATIOS = ['1:1', '4:3', '3:4', '3:2', '2:3', '16:9', '9:16'];

export function computeResolutionFromRatioAndMP(ratioStr, mp) {
  const parts = String(ratioStr || '1:1').split(':').map(Number);
  const rw = (parts.length === 2 && parts[0] > 0) ? parts[0] : 1;
  const rh = (parts.length === 2 && parts[1] > 0) ? parts[1] : 1;
  const safeMp = Math.max(0.25, Math.min(16.0, Number(mp) || 1.0));
  const targetPixels = safeMp * 1024 * 1024;
  const ratio = rw / rh;
  return {
    width: alignResolution32(Math.sqrt(targetPixels * ratio)),
    height: alignResolution32(Math.sqrt(targetPixels / ratio)),
  };
}

export function matchClosestRatio(w, h) {
  const actual = w / Math.max(1, h);
  for (const r of PRESET_RATIOS) {
    const [rw, rh] = r.split(':').map(Number);
    if (Math.abs(actual - rw / rh) / (rw / rh) <= 0.045) {
      return r;
    }
  }
  return 'custom';
}

function readAppearancePreference(key, fallback) {
  try {
    return window.localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}

export function saveAppearancePreferences() {
  try {
    const storage = window.localStorage;
    storage.setItem('cmoss_theme', state.theme);
    storage.setItem('cmoss_material', state.material);
  } catch {
    // Appearance settings remain available for the current page without storage.
  }
}

export const state = {
  view: 'studio', // 'studio' | 'design' | 'gallery' | 'loras'
  theme: readAppearancePreference('cmoss_theme', 'auto'), // 'auto' | 'light' | 'dark'
  material: readAppearancePreference('cmoss_material', 'clear'), // 'clear' | 'tinted'
  inspectorOpen: true,
  designInspectorOpen: true,

  models: {
    dits: [],
    text_encoders: [],
    vaes: [],
    loras: [],
    defaults: { dit_id: '', te_id: '', vae_id: '' },
  },
  hardware: null,

  aiPolish: {
    enabled: false,
    model: '',
    reasoning_effort: 'auto',
  },

  params: {
    dit_model: '',
    te_model: '',
    vae_model: '',
    vae_precision: 'mixed',
    host_model_policy: 'full_ram',
    cuda_graph: true,
    tiled_vae: false,
    live_preview: true,

    positive_prompt: '',
    quality_prompt: '',
    negative_prompt: '',
    use_dual_cfg: false,
    dual_cfg_style: 'regular',
    cfg_desc: 4.0,
    cfg_qual: 1.5,

    aspect_ratio: '1:1',
    megapixels: 1.0,
    width: 1024,
    height: 1024,
    steps: 20,
    sampler: 'euler',
    scheduler: 'simple',
    skip_layers: [],
    seed: -1,
    seedLocked: false,
    lastSeed: null,

    loras: [], // [{ id, name, strength, preview_url }]
  },

  job: {
    active: false,
    job_id: null,
    stage: 'idle',
    stageLabel: '',
    step: 0,
    totalSteps: 20,
    etaMs: 0,
  },

  currentResult: {
    imageUrl: '',
    filename: '',
    width: 0,
    height: 0,
    meta: null,
    zoomed: false,
  },

  gallery: {
    items: [],
    page: 1,
    pageSize: 24,
    total: 0,
    totalPages: 1,
    query: '',
  },

  loraFilter: {
    query: '',
    folder: '__all__',
  },
};
