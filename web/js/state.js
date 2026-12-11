// Centralized reactive state for cMOSS WebUI

export function alignResolution32(v) {
  const num = Number.isFinite(Number(v)) ? Number(v) : 1024;
  const rounded = Math.round(num / 32) * 32;
  return Math.max(512, Math.min(4096, rounded));
}

export function analyzeChinesePromptRisk(text) {
  const raw = String(text || '').trim();
  if (!raw) return { risky: false, cjkCount: 0, latinCount: 0 };

  let prose = '';
  if (raw.startsWith('{')) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed) &&
          ('summary' in parsed || 'items' in parsed)) {
        const parts = [];
        if (parsed.summary && typeof parsed.summary.caption === 'string') {
          parts.push(parsed.summary.caption);
        }
        if (Array.isArray(parsed.items)) {
          for (const item of parsed.items) {
            if (item && typeof item.caption === 'string') {
              parts.push(item.caption);
            }
          }
        }
        prose = parts.join('\n');
      }
    } catch {
      // Fall back to plain-text inspection
    }
  }

  if (!prose) {
    prose = raw
      .replace(/"(?:\\.|[^"\\\r\n])*"/g, ' ')
      .replace(/“[^”\r\n]*”/g, ' ')
      .replace(/「[^」\r\n]*」/g, ' ')
      .replace(/『[^』\r\n]*』/g, ' ');
  }

  const cjkMatches = prose.match(/[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]/g);
  const latinMatches = prose.match(/[A-Za-z]/g);
  const cjkCount = cjkMatches ? cjkMatches.length : 0;
  const latinCount = latinMatches ? latinMatches.length : 0;
  return {
    risky: cjkCount >= 16 && cjkCount * 2 >= latinCount,
    cjkCount,
    latinCount,
  };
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

export const DEFAULT_SAMPLING = { steps: 50, cfg_desc: 3.0, skip_layers: [22] };

export const state = {
  view: 'studio', // 'studio' | 'edit' | 'design' | 'gallery' | 'loras'
  theme: readAppearancePreference('cmoss_theme', 'auto'), // 'auto' | 'light' | 'dark'
  material: readAppearancePreference('cmoss_material', 'clear'), // 'clear' | 'tinted'
  inspectorOpen: true,
  editInspectorOpen: false,
  designInspectorOpen: true,

  models: {
    dits: [],
    text_encoders: [],
    vaes: [],
    loras: [],
    edit_loras: [],
    defaults: { dit_id: '', te_id: '', vae_id: '', edit_lora_id: '' },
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
    cfg_desc: DEFAULT_SAMPLING.cfg_desc,
    cfg_qual: 1.5,

    aspect_ratio: '1:1',
    megapixels: 1.0,
    width: 1024,
    height: 1024,
    steps: DEFAULT_SAMPLING.steps,
    sampler: 'euler',
    scheduler: 'simple',
    skip_layers: [...DEFAULT_SAMPLING.skip_layers],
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
    totalSteps: DEFAULT_SAMPLING.steps,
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

  edit: {
    purpose: 'edit', // 'edit' | 'reference' | 'custom'
    loraId: '',
    loraSource: 'edit', // 'edit' | 'regular' | 'none'
    loraStrength: 1.0,
    editFormat: 'auto', // 'auto' | 'moss_image_edit' | 'ai_toolkit' | 'ai_toolkit_no_kv'
    followRefResolution: true,
    pendingRefs: [], // [{ id, name, previewUrl, dataUrl, galleryId, width, height }]
    turns: [], // [{ id, prompt, refs, purpose, loraLabel, status, stageLabel, step, totalSteps, previewUrl, resultUrl, filename, width, height, meta, error, showCompare }]
    params: {
      width: 1024,
      height: 1024,
      aspect_ratio: '1:1',
      megapixels: 1.0,
      steps: DEFAULT_SAMPLING.steps,
      cfg_desc: DEFAULT_SAMPLING.cfg_desc,
      cfg_qual: 1.5,
      skip_layers: [...DEFAULT_SAMPLING.skip_layers],
      use_dual_cfg: false,
      dual_cfg_style: 'regular',
      sampler: 'euler',
      scheduler: 'simple',
      seed: -1,
      seedLocked: false,
      negative_prompt: '',
      quality_prompt: '',
    },
  },
};
