import {
  cancelGeneration,
  clearPromptCache,
  fetchModels,
  fetchSystemStatus,
  polishPrompt,
  restartServer,
  shutdownServer,
  subscribeJobEvents,
  submitGeneration,
} from './api.js';
import { closeDetailModal, loadGalleryPage, openDetailModal } from './gallery.js';
import {
  closeDesignModals,
  handleDesignInspectorToggle,
  initDesignStudio,
  isDesignEditorActive,
  onDesignViewActivated,
} from './design_studio.js';
import {
  initEditStudio,
  renderEditInspectorVisibility,
  sendImageToEdit,
  syncEditModels,
} from './edit_studio.js';
import { initGlassPhysics } from './glass_physics.js';
import { closeLoraInfoCard, initLoraInfoCard, renderActiveLoras, renderLoraLibrary } from './lora_picker.js';
import { basenameOf, parsePngCmossMeta } from './metadata_parser.js';
import {
  alignResolution32,
  analyzeChinesePromptRisk,
  computeResolutionFromRatioAndMP,
  matchClosestRatio,
  saveAppearancePreferences,
  state,
} from './state.js';

function updatePromptCjkWarning(bannerId, text, inlinePolishBtnId = null) {
  const banner = document.getElementById(bannerId);
  if (!banner) return;
  const risky = analyzeChinesePromptRisk(text).risky;
  banner.classList.toggle('is-hidden', !risky);
  if (inlinePolishBtnId) {
    const btn = document.getElementById(inlinePolishBtnId);
    if (btn) {
      btn.classList.toggle('is-hidden', !risky || !state.aiPolish.enabled);
    }
  }
}

let activeEventSource = null;

function showToast(message, durationMs = 2600) {
  const stack = document.getElementById('toast-stack');
  const pill = document.createElement('div');
  pill.className = 'lg-regular toast-pill';
  pill.textContent = message;
  stack.appendChild(pill);
  setTimeout(() => {
    pill.style.opacity = '0';
    pill.style.transition = 'opacity 180ms ease';
    setTimeout(() => pill.remove(), 200);
  }, durationMs);
}

function formatGiB(bytes) {
  if (!bytes) return '--';
  return (bytes / (1024 ** 3)).toFixed(1);
}

function applyThemeAndMaterial() {
  document.documentElement.setAttribute('data-theme', state.theme);
  document.documentElement.setAttribute('data-material', state.material);

  const matBtn = document.getElementById('btn-material-toggle');
  matBtn.classList.toggle('is-active', state.material === 'tinted');
}

function updateSegThumb() {
  const activeTab = document.querySelector('.seg-tab.is-active');
  const thumb = document.getElementById('nav-seg-thumb');
  if (!activeTab || !thumb) return;
  thumb.style.width = `${activeTab.offsetWidth}px`;
  thumb.style.transform = `translateX(${activeTab.offsetLeft - 4}px)`;
}

function syncInspectorToggleUI() {
  const btn = document.getElementById('btn-inspector-toggle');
  if (!btn) return;
  if (state.view === 'studio') {
    btn.classList.remove('is-hidden');
    btn.classList.toggle('is-active', state.inspectorOpen);
  } else if (state.view === 'edit') {
    btn.classList.remove('is-hidden');
    btn.classList.toggle('is-active', state.editInspectorOpen);
  } else if (state.view === 'design' && isDesignEditorActive()) {
    btn.classList.remove('is-hidden');
    btn.classList.toggle('is-active', state.designInspectorOpen);
  } else {
    btn.classList.add('is-hidden');
  }
}

function switchView(viewName) {
  closeLoraInfoCard();
  state.view = viewName;
  document.body.classList.toggle('view-is-studio', viewName === 'studio');
  document.body.classList.toggle('view-is-edit', viewName === 'edit');
  document.body.classList.toggle('view-is-design', viewName === 'design');

  document.querySelectorAll('.seg-tab').forEach((tab) => {
    const active = tab.dataset.view === viewName;
    tab.classList.toggle('is-active', active);
    tab.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  updateSegThumb();
  syncInspectorToggleUI();

  document.querySelectorAll('.view-pane').forEach((pane) => {
    pane.classList.toggle('is-active', pane.id === `view-${viewName}`);
  });

  if (viewName === 'edit') {
    renderEditInspectorVisibility();
    syncEditModels();
  } else if (viewName === 'design') {
    onDesignViewActivated();
  } else if (viewName === 'gallery') {
    loadGalleryPage(state.gallery.page, handleOpenGalleryDetail);
  } else if (viewName === 'loras') {
    renderLoraLibrary(handleLorasChanged);
  }
}

function handleOpenGalleryDetail(item) {
  openDetailModal(item, {
    onReimport: (meta) => {
      reimportMetadata(meta);
      switchView('studio');
      showToast('已应用参数');
    },
    onEdit: (galleryItem) => {
      sendImageToEdit({
        imageUrl: galleryItem.url,
        galleryId: galleryItem.id || '',
        name: galleryItem.filename || 'gallery.png',
        width: galleryItem.width || 1024,
        height: galleryItem.height || 1024,
      });
    },
    onDeleted: () => {
      showToast('已删除图像');
      loadGalleryPage(state.gallery.page, handleOpenGalleryDetail);
    },
    onToast: (msg) => showToast(msg),
  });
}

function handleLorasChanged() {
  renderActiveLoras(handleLorasChanged);
  renderLoraLibrary(handleLorasChanged);
}

let activeStageDims = null;

function layoutMediaFrame(targetW, targetH) {
  const frame = document.getElementById('studio-media-frame');
  const clip = document.getElementById('studio-media-clip');
  const dropzone = document.getElementById('canvas-dropzone');
  if (!frame || !clip || !dropzone || !targetW || !targetH) return;

  activeStageDims = { width: targetW, height: targetH };
  if (state.currentResult.zoomed) {
    clip.style.width = '';
    clip.style.height = '';
    clip.style.aspectRatio = 'auto';
    syncFrameRatioAndRing();
    return;
  }

  const cs = getComputedStyle(dropzone);
  const padX = parseFloat(cs.paddingLeft || '0') + parseFloat(cs.paddingRight || '0');
  const padY = parseFloat(cs.paddingTop || '0') + parseFloat(cs.paddingBottom || '0');
  const availW = Math.max(220, dropzone.clientWidth - padX);
  const availH = Math.max(220, dropzone.clientHeight - padY);
  const scale = Math.min(availW / targetW, availH / targetH, 1.0);
  const dispW = Math.max(160, Math.round(targetW * scale));
  const dispH = Math.max(160, Math.round(targetH * scale));

  clip.style.aspectRatio = `${targetW} / ${targetH}`;
  clip.style.width = `${dispW}px`;
  clip.style.height = `${dispH}px`;
  syncFrameRatioAndRing();
}

function syncFrameRatioAndRing() {
  const frame = document.getElementById('studio-media-frame');
  const clip = document.getElementById('studio-media-clip');
  const svg = document.getElementById('canvas-progress-ring');
  if (!frame || !clip || !svg) return;

  const rect = clip.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const pad = 4;
  const vw = w + pad * 2;
  const vh = h + pad * 2;
  svg.setAttribute('viewBox', `0 0 ${vw} ${vh}`);
  svg.querySelectorAll('rect').forEach((r) => {
    r.setAttribute('x', String(pad));
    r.setAttribute('y', String(pad));
    r.setAttribute('width', String(w));
    r.setAttribute('height', String(h));
    r.setAttribute('rx', '19');
    r.setAttribute('ry', '19');
  });
}

function setRingProgress(pct) {
  const svg = document.getElementById('canvas-progress-ring');
  if (!svg) return;
  const clamped = Math.max(0, Math.min(100, pct));
  svg.style.setProperty('--ring-progress', String(clamped));
}

function updateResolutionReadout() {
  const w = alignResolution32(state.params.width);
  const h = alignResolution32(state.params.height);
  state.params.width = w;
  state.params.height = h;

  document.getElementById('num-width').value = String(w);
  document.getElementById('rng-width').value = String(w);
  document.getElementById('num-height').value = String(h);
  document.getElementById('rng-height').value = String(h);

  const mpVal = Math.max(0.25, Math.min(16.0, state.params.megapixels));
  document.getElementById('num-mp').value = mpVal.toFixed(2);
  document.getElementById('rng-mp').value = Math.sqrt(mpVal).toFixed(2);

  document.getElementById('aligned-res-badge').textContent = `${w} × ${h}`;

  const pixels = w * h;
  const autoTiled = state.params.tiled_vae || pixels > 1536 * 1536;
  document.getElementById('tiled-vae-badge').classList.toggle('is-hidden', !autoTiled);

  document.querySelectorAll('#ratio-presets .ratio-chip').forEach((chip) => {
    chip.classList.toggle('is-active', chip.dataset.ratio === state.params.aspect_ratio);
  });
}

function applyRatioAndMP(ratioStr, mpVal) {
  state.params.aspect_ratio = ratioStr || state.params.aspect_ratio || '1:1';
  state.params.megapixels = Math.max(0.25, Math.min(16.0, Number(mpVal) || 1.0));
  const res = computeResolutionFromRatioAndMP(state.params.aspect_ratio, state.params.megapixels);
  state.params.width = res.width;
  state.params.height = res.height;
  updateResolutionReadout();
}

function syncRatioAndMPFromWH(w, h) {
  const aw = alignResolution32(w);
  const ah = alignResolution32(h);
  state.params.width = aw;
  state.params.height = ah;
  state.params.megapixels = Number(Math.max(0.25, Math.min(16.0, (aw * ah) / (1024 * 1024))).toFixed(2));
  state.params.aspect_ratio = matchClosestRatio(aw, ah);
  updateResolutionReadout();
}

function updateSkipLayersUI(params = state.params, prefix = '') {
  const activeSet = new Set(params.skip_layers);
  document.querySelectorAll(`#${prefix}skip-layer-chips .skip-chip`).forEach((chip) => {
    const layer = Number(chip.dataset.layer);
    const on = activeSet.has(layer);
    chip.classList.toggle('is-active', on);
    chip.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
  document.getElementById(`btn-${prefix}skip-clear`).classList.toggle('is-hidden', activeSet.size === 0);
  if (!prefix) updateAdvancedSummary();
}

function updateAdvancedSummary() {
  const sampLabels = { euler: 'Euler', er_sde: 'ER-SDE', lcm: 'LCM' };
  const schedLabels = { simple: 'Simple', sgm_uniform: 'SGM' };
  const parts = [
    sampLabels[state.params.sampler] || state.params.sampler,
    schedLabels[state.params.scheduler] || state.params.scheduler,
  ];
  if (state.params.skip_layers.length > 0) {
    parts.push(`Skip ${state.params.skip_layers.join(',')}`);
  }
  document.getElementById('advanced-summary-pill').textContent = parts.join(' · ');
}

function updateDualCfgUI() {
  const dual = state.params.use_dual_cfg;
  document.getElementById('chk-dual-cfg').checked = dual;
  document.getElementById('dual-cfg-quality-wrap').classList.toggle('is-hidden', !dual);
  document.getElementById('dual-cfg-controls').classList.toggle('is-hidden', !dual);
  document.getElementById('lbl-cfg-desc').textContent = dual ? 'Description CFG' : 'CFG Scale';

  const pruneNeg = dual
    ? (state.params.dual_cfg_style === 'regular' && Math.abs(state.params.cfg_qual - 1.0) < 1e-4)
    : Math.abs(state.params.cfg_desc - 1.0) < 1e-4;
  document.getElementById('cfg-prune-badge').classList.toggle('is-hidden', !pruneNeg);
}

function syncFormFromState() {
  const p = state.params;
  document.getElementById('txt-positive').value = p.positive_prompt;
  document.getElementById('txt-quality').value = p.quality_prompt;
  document.getElementById('txt-negative').value = p.negative_prompt;

  document.getElementById('num-steps').value = String(p.steps);
  document.getElementById('rng-steps').value = String(p.steps);

  document.getElementById('num-cfg-desc').value = String(p.cfg_desc);
  document.getElementById('rng-cfg-desc').value = String(p.cfg_desc);
  document.getElementById('num-cfg-qual').value = String(p.cfg_qual);
  document.getElementById('rng-cfg-qual').value = String(p.cfg_qual);
  document.getElementById('sel-dual-style').value = p.dual_cfg_style;

  document.getElementById('sel-sampler').value = p.sampler;
  document.getElementById('sel-scheduler').value = p.scheduler;
  document.getElementById('num-seed').value = String(p.seed);
  document.getElementById('btn-seed-lock').classList.toggle('is-active', p.seedLocked);

  document.getElementById('sel-vae-precision').value = p.vae_precision;
  document.getElementById('sel-host-policy').value = p.host_model_policy;
  document.getElementById('chk-cuda-graph').checked = p.cuda_graph;
  document.getElementById('chk-tiled-vae').checked = p.tiled_vae;
  document.getElementById('chk-live-preview').checked = p.live_preview;

  if (p.dit_model) document.getElementById('sel-dit').value = p.dit_model;
  if (p.te_model) document.getElementById('sel-te').value = p.te_model;
  if (p.vae_model) document.getElementById('sel-vae').value = p.vae_model;

  updateActiveModelLabel();
  updateResolutionReadout();
  updateDualCfgUI();
  updateSkipLayersUI();
  renderActiveLoras(handleLorasChanged);
  updatePromptCjkWarning('positive-cjk-warning', p.positive_prompt, 'btn-positive-cjk-polish');
}

function syncAiPolishUI(aiPolishInfo) {
  if (!aiPolishInfo || typeof aiPolishInfo !== 'object') return;
  state.aiPolish.enabled = Boolean(aiPolishInfo.enabled);
  state.aiPolish.model = aiPolishInfo.model || '';
  if (aiPolishInfo.reasoning_effort) {
    state.aiPolish.reasoning_effort = aiPolishInfo.reasoning_effort;
  }

  const polishBtn = document.getElementById('btn-prompt-modal-polish');
  if (polishBtn) {
    polishBtn.classList.toggle('is-hidden', !state.aiPolish.enabled);
  }

  const sysEl = document.getElementById('sys-ai-polish-status');
  if (sysEl) {
    sysEl.textContent = state.aiPolish.enabled
      ? `已启用 (${state.aiPolish.model || '未指定模型'})`
      : '未启用';
  }
  updatePromptCjkWarning('positive-cjk-warning', state.params.positive_prompt, 'btn-positive-cjk-polish');
}

function updateActiveModelLabel() {
  // Model selection is shown inside Settings -> 模型
}

function updateHardwareUI(hw, job, srv) {
  if (!hw) return;
  state.hardware = hw;

  const vramFree = hw.vram_free_bytes || 0;
  const vramTotal = hw.vram_total_bytes || 0;
  const vramUsed = Math.max(0, vramTotal - vramFree);
  const vramPct = vramTotal > 0 ? Math.min(100, (vramUsed / vramTotal) * 100) : 0;

  const ramAvail = hw.ram_avail_bytes || 0;
  const ramTotal = hw.ram_total_bytes || 0;
  const ramUsed = Math.max(0, ramTotal - ramAvail);
  const ramPct = ramTotal > 0 ? Math.min(100, (ramUsed / ramTotal) * 100) : 0;

  const setText = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };
  const setWidth = (id, pct) => {
    const el = document.getElementById(id);
    if (el) el.style.width = pct;
  };

  setText('mon-vram-val', `${formatGiB(vramUsed)} / ${formatGiB(vramTotal)} GiB (空闲 ${formatGiB(vramFree)} GiB)`);
  setWidth('mon-vram-bar', `${vramPct.toFixed(1)}%`);

  setText('mon-ram-val', `${formatGiB(ramUsed)} / ${formatGiB(ramTotal)} GiB (可用 ${formatGiB(ramAvail)} GiB)`);
  setWidth('mon-ram-bar', `${ramPct.toFixed(1)}%`);

  setText('mon-gpu-name', hw.gpu_name || '--');
  const arch = hw.gpu_arch || `SM ${hw.sm_major}.${hw.sm_minor}`;
  const computeUnit = hw.backend === 'ROCM' ? 'CU' : 'SM';
  setText('mon-gpu-arch', `${arch} (${hw.sm_count} ${computeUnit} · ${hw.backend})`);
  setText('mon-driver-mode', hw.driver_mode || '--');
  setText('mon-host-cache', `${formatGiB(hw.host_model_cache_bytes)} GiB`);

  const cacheCount = hw.prompt_cache_entries ?? 0;
  setText('mon-prompt-cache', `${cacheCount} 条`);
  setText('engine-cache-count', `${cacheCount} 条`);
  setText('mon-job-status', job?.busy ? `${job.stage || '运行中'} (${job.step || 0}/${job.total_steps || 0})` : '空闲');

  if (srv) {
    setText('sys-version', `cMOSS ${srv.version || '0.0.11'}`);
    setText('sys-endpoint', `${srv.host || '127.0.0.1'}:${srv.port || '--'}`);
    setText('sys-config-path', srv.config_path || '--');
    if (srv.paths) {
      setText('sys-dit-dir', srv.paths.dit_dir || '--');
      setText('sys-lora-dir', srv.paths.lora_dir || '--');
      setText('sys-edit-lora-dir', srv.paths.edit_lora_dir || '--');
      setText('sys-default-edit-lora', srv.paths.default_edit_lora_path || '自动选择');
      setText('sys-output-dir', srv.paths.output_dir || '--');
    }
    if (srv.ai_polish) {
      syncAiPolishUI(srv.ai_polish);
    }
  }
}

function populateModelSelects(data) {
  state.models = data;
  const fill = (selectId, items, currentVal, fallbackId) => {
    const sel = document.getElementById(selectId);
    sel.innerHTML = '';
    for (const item of items || []) {
      const opt = document.createElement('option');
      opt.value = item.id;
      opt.textContent = `${item.name} (${formatGiB(item.size_bytes)} GiB)`;
      sel.appendChild(opt);
    }
    const exists = (items || []).some((x) => x.id === currentVal);
    if (exists) {
      sel.value = currentVal;
      return currentVal;
    }
    const def = fallbackId || (items?.[0]?.id ?? '');
    sel.value = def;
    return def;
  };

  state.params.dit_model = fill('sel-dit', data.dits, state.params.dit_model, data.defaults?.dit_id);
  state.params.te_model = fill('sel-te', data.text_encoders, state.params.te_model, data.defaults?.te_id);
  state.params.vae_model = fill('sel-vae', data.vaes, state.params.vae_model, data.defaults?.vae_id);

  updateActiveModelLabel();
  syncEditModels();
  if (data.ai_polish) {
    syncAiPolishUI(data.ai_polish);
  }
  updateHardwareUI(data.hardware, data.job);
}

function matchModelByPath(list, pathOrName) {
  if (!pathOrName || !list) return '';
  const target = basenameOf(pathOrName).toLowerCase();
  const hit = list.find((m) => m.id.toLowerCase() === target || m.path.toLowerCase() === pathOrName.toLowerCase());
  return hit ? hit.id : '';
}

function reimportMetadata(meta) {
  const p = state.params;
  p.positive_prompt = meta.prompts?.positive || '';
  p.quality_prompt = meta.prompts?.quality || '';
  p.negative_prompt = meta.prompts?.negative || '';

  p.use_dual_cfg = Boolean(meta.dual_cfg?.enabled);
  p.dual_cfg_style = meta.dual_cfg?.style || 'regular';
  if (meta.dual_cfg?.cfg_desc !== undefined) p.cfg_desc = Number(meta.dual_cfg.cfg_desc);
  if (meta.dual_cfg?.cfg_qual !== undefined) p.cfg_qual = Number(meta.dual_cfg.cfg_qual);

  const samp = meta.sampling || {};
  if (samp.sampler) p.sampler = samp.sampler;
  if (samp.scheduler) p.scheduler = samp.scheduler;
  if (samp.steps !== undefined) p.steps = Number(samp.steps);
  if (samp.seed !== undefined) {
    p.seed = Number(samp.seed);
    p.seedLocked = true;
  }
  p.skip_layers = Array.isArray(samp.skip_layers)
    ? [...new Set(samp.skip_layers.map(Number).filter((n) => Number.isFinite(n) && n > 0))].sort((a, b) => a - b)
    : [];

  if (meta.resolution?.width && meta.resolution?.height) {
    syncRatioAndMPFromWH(meta.resolution.width, meta.resolution.height);
  }
  if (meta.resolution?.tiled_vae !== undefined) p.tiled_vae = Boolean(meta.resolution.tiled_vae);

  const matchedDit = matchModelByPath(state.models.dits, meta.models?.dit?.path);
  const matchedTe = matchModelByPath(state.models.text_encoders, meta.models?.text_encoder?.path);
  const matchedVae = matchModelByPath(state.models.vaes, meta.models?.vae?.path);
  if (matchedDit) p.dit_model = matchedDit;
  if (matchedTe) p.te_model = matchedTe;
  if (matchedVae) p.vae_model = matchedVae;

  const newLoras = [];
  if (Array.isArray(meta.loras)) {
    for (const l of meta.loras) {
      const targetName = basenameOf(l.path).toLowerCase();
      const found = (state.models.loras || []).find(
        (x) => x.path.toLowerCase() === String(l.path).toLowerCase() || basenameOf(x.id).toLowerCase() === targetName
      );
      if (found) {
        newLoras.push({
          id: found.id,
          name: found.name,
          strength: Number(l.strength ?? 1.0),
          preview_url: found.preview_url || '',
        });
      }
    }
  }
  p.loras = newLoras;
  syncFormFromState();
}

function setJobRunningUI(running) {
  state.job.active = running;
  document.getElementById('btn-generate').disabled = running;
  document.getElementById('btn-generate').classList.toggle('is-hidden', running);
  document.getElementById('btn-cancel').classList.toggle('is-hidden', !running);
  document.getElementById('job-progress-info').classList.toggle('is-hidden', !running);
}

async function handleGenerate() {
  if (state.job.active) return;

  const prompt = state.params.positive_prompt.trim();
  if (!prompt) {
    showToast('请先输入画面描述词 (Positive Prompt)');
    document.getElementById('txt-positive').focus();
    return;
  }

  const payload = {
    dit_model: state.params.dit_model,
    te_model: state.params.te_model,
    vae_model: state.params.vae_model,
    vae_precision: state.params.vae_precision,
    host_model_policy: state.params.host_model_policy,
    cuda_graph: state.params.cuda_graph,
    tiled_vae: state.params.tiled_vae,
    live_preview: state.params.live_preview,

    positive_prompt: prompt,
    quality_prompt: state.params.quality_prompt,
    negative_prompt: state.params.negative_prompt,
    use_dual_cfg: state.params.use_dual_cfg,
    dual_cfg_style: state.params.dual_cfg_style,
    cfg_desc: state.params.cfg_desc,
    cfg_qual: state.params.cfg_qual,

    width: alignResolution32(state.params.width),
    height: alignResolution32(state.params.height),
    steps: state.params.steps,
    sampler: state.params.sampler,
    scheduler: state.params.scheduler,
    skip_layers: [...state.params.skip_layers],
    seed: state.params.seedLocked && state.params.lastSeed !== null ? state.params.lastSeed : state.params.seed,
    loras: state.params.loras.map((l) => ({ id: l.id, strength: l.strength })),
  };

  const frame = document.getElementById('studio-media-frame');
  const clip = document.getElementById('studio-media-clip');
  const genBg = document.getElementById('studio-generating-bg');
  const genStatus = document.getElementById('gen-center-status');
  const previewImg = document.getElementById('studio-preview-img');
  const finalImg = document.getElementById('studio-final-img');
  const overlayBar = document.getElementById('canvas-media-overlay');

  setJobRunningUI(true);
  document.getElementById('progress-stage-label').textContent = '准备中';
  document.getElementById('progress-metrics-label').textContent = `0 / ${payload.steps}`;

  document.getElementById('studio-empty').classList.add('is-hidden');
  frame.classList.remove('is-hidden', 'is-complete-flash');
  frame.classList.add('is-generating');
  state.currentResult.zoomed = false;
  frame.classList.remove('is-zoomed');
  document.getElementById('zoom-label').textContent = '适应';
  layoutMediaFrame(payload.width, payload.height);
  if (!state.currentResult.imageUrl) {
    genBg.classList.remove('is-hidden');
    genStatus.textContent = '准备中';
    previewImg.classList.add('is-hidden');
    finalImg.classList.add('is-hidden');
    overlayBar.classList.add('is-hidden');
  }
  setRingProgress(4);
  requestAnimationFrame(() => layoutMediaFrame(payload.width, payload.height));

  try {
    const resp = await submitGeneration(payload);
    state.job.job_id = resp.job_id;
    state.params.lastSeed = resp.seed;
    if (state.params.seedLocked) {
      document.getElementById('num-seed').value = String(resp.seed);
    }

    if (activeEventSource) {
      activeEventSource.close();
      activeEventSource = null;
    }

    activeEventSource = subscribeJobEvents(resp.job_id, {
      onStageChange: (ev) => {
        const label = ev.label || ev.stage;
        document.getElementById('progress-stage-label').textContent = label;
        genStatus.textContent = label;
        if (ev.stage === 'loading_te' || ev.stage === 'encoding_prompts') {
          setRingProgress(10);
        } else if (ev.stage === 'loading_dit') {
          setRingProgress(16);
        } else if (ev.stage === 'decoding_vae' || ev.stage === 'loading_vae') {
          setRingProgress(95);
        }
      },
      onStepProgress: (ev) => {
        const pct = 18 + (ev.progress || 0) * 74;
        const etaSec = ((ev.eta_ms || 0) / 1000).toFixed(1);
        document.getElementById('progress-stage-label').textContent = '采样中';
        document.getElementById('progress-metrics-label').textContent = `${ev.step} / ${ev.total_steps} · ${etaSec}s`;
        setRingProgress(pct);

        if (ev.preview_data_url) {
          genBg.classList.add('is-hidden');
          previewImg.src = ev.preview_data_url;
          previewImg.classList.remove('is-hidden');
          finalImg.classList.add('is-hidden');
        }
      },
      onCompleted: (ev) => {
        setJobRunningUI(false);
        genBg.classList.add('is-hidden');
        overlayBar.classList.remove('is-hidden');
        layoutMediaFrame(ev.width, ev.height);
        finalImg.src = ev.image_url;
        finalImg.onload = () => {
          previewImg.classList.add('is-hidden');
          finalImg.classList.remove('is-hidden');
          layoutMediaFrame(ev.width, ev.height);
        };

        setRingProgress(100);
        frame.classList.remove('is-generating');
        frame.classList.add('is-complete-flash');
        setTimeout(() => {
          frame.classList.remove('is-complete-flash');
          setRingProgress(0);
        }, 900);

        state.currentResult = {
          imageUrl: ev.image_url,
          filename: ev.id ? ev.id.split('/').pop() : 'cmoss_output.png',
          width: ev.width,
          height: ev.height,
          meta: ev.meta || null,
          zoomed: false,
        };
        const dl = document.getElementById('btn-download-current');
        dl.href = ev.image_url;
        dl.download = state.currentResult.filename;

        const sec = ((ev.total_ms || 0) / 1000).toFixed(2);
        showToast(`生成完成 (${ev.width}×${ev.height}) · ${sec}s`);
        refreshTelemetry();
      },
      onCancelled: (ev) => {
        setJobRunningUI(false);
        frame.classList.remove('is-generating', 'is-complete-flash');
        setRingProgress(0);
        if (!state.currentResult.imageUrl) {
          frame.classList.add('is-hidden');
          document.getElementById('studio-empty').classList.remove('is-hidden');
        }
        showToast(ev.message || '已取消');
        refreshTelemetry();
      },
      onError: (ev) => {
        setJobRunningUI(false);
        frame.classList.remove('is-generating', 'is-complete-flash');
        setRingProgress(0);
        if (!state.currentResult.imageUrl) {
          frame.classList.add('is-hidden');
          document.getElementById('studio-empty').classList.remove('is-hidden');
        }
        showToast(`生成失败: ${ev.message || '未知错误'}`, 4200);
        refreshTelemetry();
      },
    });
  } catch (err) {
    setJobRunningUI(false);
    frame.classList.remove('is-generating', 'is-complete-flash');
    setRingProgress(0);
    showToast(err.message || '生成请求失败', 4000);
  }
}

async function refreshTelemetry() {
  try {
    const sys = await fetchSystemStatus();
    updateHardwareUI(sys.hardware, sys.job, sys.server);
  } catch {
    // Ignore transient polling failure
  }
}

function bindSliderPair(rangeId, numId, onValue) {
  const rng = document.getElementById(rangeId);
  const num = document.getElementById(numId);
  rng.addEventListener('input', () => {
    num.value = rng.value;
    onValue(Number(rng.value));
  });
  num.addEventListener('change', () => {
    const v = Number(num.value);
    rng.value = String(v);
    onValue(v);
  });
}

function bindEvents() {
  // Segmented tabs
  document.querySelectorAll('.seg-tab').forEach((tab) => {
    tab.addEventListener('click', () => switchView(tab.dataset.view));
  });
  window.addEventListener('resize', updateSegThumb);

  // Theme & Material toggles
  document.getElementById('btn-theme-toggle').addEventListener('click', () => {
    const order = ['auto', 'light', 'dark'];
    state.theme = order[(order.indexOf(state.theme) + 1) % order.length];
    applyThemeAndMaterial();
    saveAppearancePreferences();
    const labels = { auto: '跟随系统外观', light: '浅色外观', dark: '深色外观' };
    showToast(labels[state.theme]);
  });

  document.getElementById('btn-material-toggle').addEventListener('click', () => {
    state.material = state.material === 'clear' ? 'tinted' : 'clear';
    applyThemeAndMaterial();
    saveAppearancePreferences();
    showToast(state.material === 'clear' ? 'Liquid Glass · 通透模式 (Clear)' : 'Liquid Glass · 着色模式 (Tinted)');
  });

  document.getElementById('btn-inspector-toggle').addEventListener('click', () => {
    if (state.view === 'edit') {
      state.editInspectorOpen = !state.editInspectorOpen;
      renderEditInspectorVisibility();
      syncInspectorToggleUI();
      return;
    }
    if (state.view === 'design' && isDesignEditorActive()) {
      handleDesignInspectorToggle();
      return;
    }
    state.inspectorOpen = !state.inspectorOpen;
    document.body.classList.toggle('inspector-collapsed', !state.inspectorOpen);
    syncInspectorToggleUI();
    setTimeout(() => {
      if (activeStageDims) layoutMediaFrame(activeStageDims.width, activeStageDims.height);
    }, 260);
  });

  document.getElementById('btn-edit-current')?.addEventListener('click', () => {
    if (!state.currentResult.imageUrl) return;
    sendImageToEdit({
      imageUrl: state.currentResult.imageUrl,
      galleryId: state.currentResult.filename || '',
      name: state.currentResult.filename || 'studio_output.png',
      width: state.currentResult.width || 1024,
      height: state.currentResult.height || 1024,
    });
  });

  // Apple iOS 26 Settings Window
  const settingsBtn = document.getElementById('btn-settings');
  const settingsBackdrop = document.getElementById('settings-modal-backdrop');
  const settingsClose = document.getElementById('btn-settings-close');
  let settingsPollTimer = null;

  const openSettings = (ev) => {
    ev?.stopPropagation();
    settingsBackdrop.classList.remove('is-hidden');
    settingsBackdrop.style.display = 'flex';
    settingsBtn.setAttribute('aria-expanded', 'true');
    refreshTelemetry();
    clearInterval(settingsPollTimer);
    settingsPollTimer = setInterval(refreshTelemetry, 2000);
  };

  const closeSettings = () => {
    settingsBackdrop.classList.add('is-hidden');
    settingsBackdrop.style.display = 'none';
    settingsBtn.setAttribute('aria-expanded', 'false');
    clearInterval(settingsPollTimer);
    settingsPollTimer = null;
  };

  settingsBtn.addEventListener('click', openSettings);
  settingsClose.addEventListener('click', closeSettings);
  settingsBackdrop.addEventListener('click', (ev) => {
    if (ev.target === settingsBackdrop) closeSettings();
  });

  const tabTitles = { models: '模型', engine: '推理', monitor: '占用', system: '系统' };
  document.querySelectorAll('.settings-nav-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.settingsTab;
      document.querySelectorAll('.settings-nav-item').forEach((b) => {
        const active = b.dataset.settingsTab === tab;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-selected', active ? 'true' : 'false');
      });
      document.querySelectorAll('.settings-pane').forEach((p) => {
        p.classList.toggle('is-active', p.id === `settings-pane-${tab}`);
      });
      document.getElementById('settings-pane-title').textContent = tabTitles[tab] || tab;
    });
  });

  const doRescanModels = async () => {
    try {
      const data = await fetchModels(true);
      populateModelSelects(data);
      if (state.view === 'loras') {
        renderLoraLibrary(handleLorasChanged);
      }
      showToast('已重新扫描模型');
    } catch (err) {
      showToast(err.message);
    }
  };
  document.getElementById('btn-refresh-models').addEventListener('click', doRescanModels);
  document.getElementById('btn-sys-rescan').addEventListener('click', doRescanModels);

  const doClearCache = async () => {
    try {
      await clearPromptCache();
      await refreshTelemetry();
      showToast('已清空 Prompt 缓存');
    } catch (err) {
      showToast(err.message);
    }
  };
  document.getElementById('btn-clear-cache').addEventListener('click', doClearCache);
  document.getElementById('btn-sys-clear-cache').addEventListener('click', doClearCache);

  document.getElementById('btn-sys-restart').addEventListener('click', async () => {
    try {
      await restartServer();
      showToast('正在重启服务...');
      const started = Date.now();
      const poll = setInterval(async () => {
        if (Date.now() - started > 25000) {
          clearInterval(poll);
          showToast('服务重启超时，请检查终端', 4000);
          return;
        }
        try {
          await fetchSystemStatus();
          clearInterval(poll);
          const data = await fetchModels(false);
          populateModelSelects(data);
          await refreshTelemetry();
          showToast('服务已重启并重新连接');
        } catch {
          // Still restarting
        }
      }, 600);
    } catch (err) {
      showToast(err.message, 3600);
    }
  });

  let shutdownArmTimer = null;
  document.getElementById('btn-sys-shutdown').addEventListener('click', async () => {
    const lbl = document.getElementById('lbl-sys-shutdown');
    if (lbl.dataset.armed !== '1') {
      lbl.dataset.armed = '1';
      lbl.textContent = '确认关闭';
      clearTimeout(shutdownArmTimer);
      shutdownArmTimer = setTimeout(() => {
        lbl.dataset.armed = '0';
        lbl.textContent = '关闭';
      }, 3000);
      return;
    }
    try {
      await shutdownServer();
      closeSettings();
      showToast('服务已关闭', 5000);
    } catch (err) {
      showToast(err.message, 3600);
    }
  });

  // Model & Backend selects
  document.getElementById('sel-dit').addEventListener('change', (e) => {
    state.params.dit_model = e.target.value;
    updateActiveModelLabel();
    updateResolutionReadout();
  });
  document.getElementById('sel-te').addEventListener('change', (e) => { state.params.te_model = e.target.value; });
  document.getElementById('sel-vae').addEventListener('change', (e) => { state.params.vae_model = e.target.value; });
  document.getElementById('sel-vae-precision').addEventListener('change', (e) => { state.params.vae_precision = e.target.value; });
  document.getElementById('sel-host-policy').addEventListener('change', (e) => { state.params.host_model_policy = e.target.value; });
  document.getElementById('chk-cuda-graph').addEventListener('change', (e) => { state.params.cuda_graph = e.target.checked; });
  document.getElementById('chk-tiled-vae').addEventListener('change', (e) => {
    state.params.tiled_vae = e.target.checked;
    updateResolutionReadout();
  });
  document.getElementById('chk-live-preview').addEventListener('change', (e) => { state.params.live_preview = e.target.checked; });

  // Prompts & Dual CFG
  document.getElementById('txt-positive').addEventListener('input', (e) => {
    state.params.positive_prompt = e.target.value;
    updatePromptCjkWarning('positive-cjk-warning', e.target.value, 'btn-positive-cjk-polish');
  });
  const positiveCjkPolishBtn = document.getElementById('btn-positive-cjk-polish');
  if (positiveCjkPolishBtn) {
    positiveCjkPolishBtn.addEventListener('click', async () => {
      if (!state.aiPolish.enabled) return;
      const rawText = state.params.positive_prompt.trim();
      if (!rawText) return;
      positiveCjkPolishBtn.disabled = true;
      positiveCjkPolishBtn.textContent = '润色中...';
      try {
        const res = await polishPrompt({ prompt: rawText, field_type: 'positive' });
        const polished = res.polished_prompt || '';
        if (!polished) throw new Error('模型未返回有效润色文本');
        state.params.positive_prompt = polished;
        document.getElementById('txt-positive').value = polished;
        updatePromptCjkWarning('positive-cjk-warning', polished, 'btn-positive-cjk-polish');
        const sec = ((res.elapsed_ms || 0) / 1000).toFixed(1);
        showToast(`AI 润色完成 (${sec}s)`);
      } catch (err) {
        showToast(`AI 润色失败: ${err.message || '未知错误'}`, 4200);
      } finally {
        positiveCjkPolishBtn.disabled = false;
        positiveCjkPolishBtn.textContent = '一键 AI 润色为英文';
      }
    });
  }
  document.getElementById('txt-quality').addEventListener('input', (e) => { state.params.quality_prompt = e.target.value; });
  document.getElementById('txt-negative').addEventListener('input', (e) => { state.params.negative_prompt = e.target.value; });
  document.getElementById('chk-dual-cfg').addEventListener('change', (e) => {
    state.params.use_dual_cfg = e.target.checked;
    updateDualCfgUI();
  });
  document.getElementById('sel-dual-style').addEventListener('change', (e) => {
    state.params.dual_cfg_style = e.target.value;
    updateDualCfgUI();
  });

  // Expanded Prompt Editor Modal
  const promptBackdrop = document.getElementById('prompt-modal-backdrop');
  const promptModalTitle = document.getElementById('prompt-modal-title');
  const promptModalCount = document.getElementById('prompt-modal-count');
  const promptModalTextarea = document.getElementById('prompt-modal-textarea');
  const promptPolishBtn = document.getElementById('btn-prompt-modal-polish');
  const promptPolishLabel = document.getElementById('btn-prompt-modal-polish-label');
  const promptClearBtn = document.getElementById('btn-prompt-modal-clear');
  let activePromptTarget = null; // { targetEl, stateKey, promptType }
  let activePolishAbort = null;

  const updatePromptModalCount = (val) => {
    promptModalCount.textContent = `${val.length} 字`;
    const pt = activePromptTarget?.promptType || 'positive';
    if (pt === 'positive' || pt === 'design_summary' || pt === 'region_caption') {
      updatePromptCjkWarning('prompt-modal-cjk-warning', val);
    } else {
      document.getElementById('prompt-modal-cjk-warning')?.classList.add('is-hidden');
    }
  };

  const syncPromptFromModal = (val) => {
    if (!activePromptTarget) return;
    activePromptTarget.targetEl.value = val;
    if (activePromptTarget.stateKey && activePromptTarget.stateKey in state.params) {
      state.params[activePromptTarget.stateKey] = val;
    } else {
      activePromptTarget.targetEl.dispatchEvent(new Event('input', { bubbles: true }));
    }
    updatePromptModalCount(val);
  };

  const openPromptModal = (targetId, stateKey, title, promptType = 'positive') => {
    const targetEl = document.getElementById(targetId);
    if (!targetEl) return;
    activePromptTarget = { targetEl, stateKey, promptType };
    promptModalTitle.textContent = title || '提示词编辑';
    promptModalTextarea.value = targetEl.value;
    promptModalTextarea.placeholder = targetEl.placeholder || '在此查看或编辑完整提示词...';
    updatePromptModalCount(targetEl.value);
    promptBackdrop.classList.remove('is-hidden');
    promptBackdrop.style.display = 'flex';
    promptModalTextarea.focus();
    const end = promptModalTextarea.value.length;
    promptModalTextarea.setSelectionRange(end, end);
  };

  const closePromptModal = () => {
    if (promptBackdrop.classList.contains('is-hidden')) return;
    if (activePolishAbort) {
      activePolishAbort.abort();
      activePolishAbort = null;
    }
    promptBackdrop.classList.add('is-hidden');
    promptBackdrop.style.display = 'none';
    const prevTarget = activePromptTarget?.targetEl;
    activePromptTarget = null;
    prevTarget?.focus();
  };

  document.querySelectorAll('.prompt-expand-btn').forEach((btn) => {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      openPromptModal(
        btn.dataset.promptTarget,
        btn.dataset.promptKey,
        btn.dataset.promptTitle,
        btn.dataset.promptType || 'positive'
      );
    });
  });

  if (promptPolishBtn) {
    promptPolishBtn.addEventListener('click', async () => {
      if (!state.aiPolish.enabled || activePolishAbort) return;
      const rawText = promptModalTextarea.value.trim();
      if (!rawText) {
        showToast('请先输入待润色的提示词');
        promptModalTextarea.focus();
        return;
      }

      const fieldType = activePromptTarget?.promptType || 'positive';
      const ctrl = new AbortController();
      activePolishAbort = ctrl;

      promptPolishBtn.disabled = true;
      promptPolishBtn.classList.add('is-loading');
      if (promptPolishLabel) promptPolishLabel.textContent = '润色中...';
      promptModalTextarea.disabled = true;
      if (promptClearBtn) promptClearBtn.disabled = true;

      try {
        const res = await polishPrompt({ prompt: rawText, field_type: fieldType }, ctrl.signal);
        if (ctrl.signal.aborted) return;
        const polished = res.polished_prompt || '';
        if (!polished) {
          throw new Error('模型未返回有效润色文本');
        }
        promptModalTextarea.value = polished;
        syncPromptFromModal(polished);
        const sec = ((res.elapsed_ms || 0) / 1000).toFixed(1);
        showToast(`AI 润色完成 (${sec}s)`);
      } catch (err) {
        if (err?.name !== 'AbortError') {
          showToast(`AI 润色失败: ${err.message || '未知错误'}`, 4200);
        }
      } finally {
        if (activePolishAbort === ctrl) {
          activePolishAbort = null;
        }
        promptPolishBtn.disabled = false;
        promptPolishBtn.classList.remove('is-loading');
        if (promptPolishLabel) promptPolishLabel.textContent = 'AI 润色';
        promptModalTextarea.disabled = false;
        if (promptClearBtn) promptClearBtn.disabled = false;
        if (!promptBackdrop.classList.contains('is-hidden')) {
          promptModalTextarea.focus();
        }
      }
    });
  }

  promptModalTextarea.addEventListener('input', (e) => {
    syncPromptFromModal(e.target.value);
  });

  document.getElementById('btn-prompt-modal-close').addEventListener('click', closePromptModal);
  document.getElementById('btn-prompt-modal-done').addEventListener('click', closePromptModal);
  promptBackdrop.addEventListener('click', (ev) => {
    if (ev.target === promptBackdrop) closePromptModal();
  });

  document.getElementById('btn-prompt-modal-clear').addEventListener('click', () => {
    promptModalTextarea.value = '';
    syncPromptFromModal('');
    promptModalTextarea.focus();
  });

  document.getElementById('btn-prompt-modal-copy').addEventListener('click', async () => {
    const text = promptModalTextarea.value;
    try {
      await navigator.clipboard.writeText(text);
      showToast('已复制提示词');
    } catch {
      promptModalTextarea.select();
      document.execCommand('copy');
      showToast('已复制提示词');
    }
  });

  // Starter chips
  document.querySelectorAll('.starter-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      state.params.positive_prompt = chip.dataset.prompt || '';
      document.getElementById('txt-positive').value = state.params.positive_prompt;
      updatePromptCjkWarning('positive-cjk-warning', state.params.positive_prompt, 'btn-positive-cjk-polish');
      document.getElementById('txt-positive').focus();
    });
  });

  // Collapsible disclosure cards (Resolution custom W/H & Advanced parameters)
  const bindDisclosure = (btnId, cardId) => {
    const btn = document.getElementById(btnId);
    const card = document.getElementById(cardId);
    btn.addEventListener('click', () => {
      const collapsed = card.classList.toggle('is-hidden');
      btn.classList.toggle('is-open', !collapsed);
      btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    });
  };
  bindDisclosure('btn-res-expand', 'res-detail-card');
  bindDisclosure('btn-advanced-expand', 'advanced-params-card');

  // Ratio + Megapixel Resolution Controls
  document.querySelectorAll('#ratio-presets .ratio-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      applyRatioAndMP(chip.dataset.ratio, state.params.megapixels);
    });
  });

  const rngMp = document.getElementById('rng-mp');
  const numMp = document.getElementById('num-mp');
  rngMp.addEventListener('input', () => {
    const v = Number(rngMp.value);
    const mp = Number(Math.max(0.25, Math.min(16.0, v * v)).toFixed(2));
    applyRatioAndMP(state.params.aspect_ratio === 'custom' ? '1:1' : state.params.aspect_ratio, mp);
  });
  numMp.addEventListener('change', () => {
    const mp = Number(Math.max(0.25, Math.min(16.0, Number(numMp.value) || 1.0)).toFixed(2));
    applyRatioAndMP(state.params.aspect_ratio === 'custom' ? '1:1' : state.params.aspect_ratio, mp);
  });

  bindSliderPair('rng-width', 'num-width', (v) => { syncRatioAndMPFromWH(v, state.params.height); });
  bindSliderPair('rng-height', 'num-height', (v) => { syncRatioAndMPFromWH(state.params.width, v); });
  document.getElementById('btn-swap-res').addEventListener('click', () => {
    syncRatioAndMPFromWH(state.params.height, state.params.width);
  });

  // Sampling & Multi-select Layer Skip
  bindSliderPair('rng-steps', 'num-steps', (v) => { state.params.steps = Math.max(1, Math.min(100, Math.round(v))); });
  bindSliderPair('rng-cfg-desc', 'num-cfg-desc', (v) => { state.params.cfg_desc = v; updateDualCfgUI(); });
  bindSliderPair('rng-cfg-qual', 'num-cfg-qual', (v) => { state.params.cfg_qual = v; updateDualCfgUI(); });

  for (const [prefix, params] of [['', state.params], ['edit-', state.edit.params]]) {
    document.querySelectorAll(`#${prefix}skip-layer-chips .skip-chip`).forEach((chip) => {
      chip.addEventListener('click', () => {
        const layer = Number(chip.dataset.layer);
        const set = new Set(params.skip_layers);
        if (set.has(layer)) set.delete(layer);
        else set.add(layer);
        params.skip_layers = [...set].sort((a, b) => a - b);
        updateSkipLayersUI(params, prefix);
      });
    });
    document.getElementById(`btn-${prefix}skip-clear`).addEventListener('click', () => {
      params.skip_layers = [];
      updateSkipLayersUI(params, prefix);
    });
    updateSkipLayersUI(params, prefix);
  }

  document.getElementById('sel-sampler').addEventListener('change', (e) => {
    state.params.sampler = e.target.value;
    updateAdvancedSummary();
  });
  document.getElementById('sel-scheduler').addEventListener('change', (e) => {
    state.params.scheduler = e.target.value;
    updateAdvancedSummary();
  });
  document.getElementById('num-seed').addEventListener('change', (e) => {
    const v = Number(e.target.value);
    state.params.seed = Number.isFinite(v) ? Math.trunc(v) : -1;
  });
  document.getElementById('btn-seed-random').addEventListener('click', () => {
    state.params.seed = -1;
    state.params.seedLocked = false;
    document.getElementById('num-seed').value = '-1';
    document.getElementById('btn-seed-lock').classList.remove('is-active');
  });
  document.getElementById('btn-seed-lock').addEventListener('click', (e) => {
    state.params.seedLocked = !state.params.seedLocked;
    if (state.params.seedLocked && state.params.seed < 0 && state.params.lastSeed !== null) {
      state.params.seed = state.params.lastSeed;
      document.getElementById('num-seed').value = String(state.params.seed);
    }
    e.currentTarget.classList.toggle('is-active', state.params.seedLocked);
  });

  // LoRA navigation & filtering
  document.getElementById('btn-open-lora-tab').addEventListener('click', () => switchView('loras'));
  document.getElementById('lora-search').addEventListener('input', (e) => {
    state.loraFilter.query = e.target.value;
    renderLoraLibrary(handleLorasChanged);
  });
  document.getElementById('btn-lora-clear').addEventListener('click', () => {
    state.params.loras = [];
    handleLorasChanged();
    showToast('已清空已选 LoRA');
  });

  // Gallery search & pagination
  let galleryTimer = null;
  document.getElementById('gallery-search').addEventListener('input', (e) => {
    state.gallery.query = e.target.value;
    clearTimeout(galleryTimer);
    galleryTimer = setTimeout(() => loadGalleryPage(1, handleOpenGalleryDetail), 220);
  });
  document.getElementById('btn-gallery-refresh').addEventListener('click', () => loadGalleryPage(state.gallery.page, handleOpenGalleryDetail));
  document.getElementById('btn-gallery-prev').addEventListener('click', () => {
    if (state.gallery.page > 1) loadGalleryPage(state.gallery.page - 1, handleOpenGalleryDetail);
  });
  document.getElementById('btn-gallery-next').addEventListener('click', () => {
    if (state.gallery.page < state.gallery.totalPages) loadGalleryPage(state.gallery.page + 1, handleOpenGalleryDetail);
  });

  // Canvas overlay actions
  document.getElementById('btn-zoom-toggle').addEventListener('click', () => {
    state.currentResult.zoomed = !state.currentResult.zoomed;
    document.getElementById('studio-media-frame').classList.toggle('is-zoomed', state.currentResult.zoomed);
    document.getElementById('zoom-label').textContent = state.currentResult.zoomed ? '100%' : '适应';
    if (activeStageDims) layoutMediaFrame(activeStageDims.width, activeStageDims.height);
  });
  document.getElementById('btn-inspect-current').addEventListener('click', () => {
    if (!state.currentResult.imageUrl) return;
    openDetailModal({
      url: state.currentResult.imageUrl,
      filename: state.currentResult.filename,
      width: state.currentResult.width,
      height: state.currentResult.height,
      meta: state.currentResult.meta,
    }, {
      onReimport: (meta) => {
        reimportMetadata(meta);
        showToast('已应用参数');
      },
      onToast: (msg) => showToast(msg),
    });
  });

  // Detail modal close
  document.getElementById('btn-detail-close').addEventListener('click', closeDetailModal);
  document.getElementById('detail-modal-backdrop').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeDetailModal();
  });

  // Generate & Cancel
  document.getElementById('btn-generate').addEventListener('click', handleGenerate);
  document.getElementById('btn-cancel').addEventListener('click', async () => {
    await cancelGeneration(state.job.job_id || '');
    showToast('已发送中断请求');
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      if (state.view === 'studio') {
        e.preventDefault();
        closePromptModal();
        handleGenerate();
      }
    } else if (e.key === 'Escape') {
      if (!promptBackdrop.classList.contains('is-hidden')) {
        closePromptModal();
        return;
      }
      closeLoraInfoCard();
      closeDetailModal();
      closeSettings();
      closeDesignModals();
    }
  });

  // Keep luminous perimeter ring & image fit sized to canvas dropzone
  const dropzone = document.getElementById('canvas-dropzone');
  const mediaClip = document.getElementById('studio-media-clip');
  if (typeof ResizeObserver !== 'undefined') {
    if (mediaClip) new ResizeObserver(() => syncFrameRatioAndRing()).observe(mediaClip);
    if (dropzone) {
      new ResizeObserver(() => {
        if (activeStageDims) layoutMediaFrame(activeStageDims.width, activeStageDims.height);
      }).observe(dropzone);
    }
  }

  // Drag & Drop PNG onto canvas to parse cmoss_meta
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('is-drag-over');
  });
  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('is-drag-over');
  });
  dropzone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropzone.classList.remove('is-drag-over');
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    try {
      const meta = await parsePngCmossMeta(file);
      reimportMetadata(meta);
      showToast(`已从 ${file.name} 回填全部生成参数`);
    } catch (err) {
      showToast(err.message || '无法解析 PNG 元数据', 3600);
    }
  });
}

async function boot() {
  document.body.classList.add('view-is-studio');
  applyThemeAndMaterial();
  initGlassPhysics();
  initLoraInfoCard({ onToast: showToast });
  bindEvents();
  syncInspectorToggleUI();
  requestAnimationFrame(updateSegThumb);

  initEditStudio({
    switchView,
    showToast,
    syncInspectorToggleUI,
    refreshGallery: () => {
      if (state.view === 'gallery') {
        loadGalleryPage(state.gallery.page, handleOpenGalleryDetail);
      }
    },
  });

  initDesignStudio({
    showToast,
    syncInspectorToggleUI,
    onImportToStudio: ({ compiledPrompt, width, height, designName }) => {
      state.params.positive_prompt = compiledPrompt;
      document.getElementById('txt-positive').value = compiledPrompt;
      updatePromptCjkWarning('positive-cjk-warning', compiledPrompt, 'btn-positive-cjk-polish');
      syncRatioAndMPFromWH(width, height);
      if (!state.inspectorOpen) {
        state.inspectorOpen = true;
        document.body.classList.remove('inspector-collapsed');
      }
      switchView('studio');
      const alignedW = state.params.width;
      const alignedH = state.params.height;
      const alignNote = (alignedW !== width || alignedH !== height)
        ? `（已对齐至 ${alignedW}×${alignedH}）`
        : `（${alignedW}×${alignedH}）`;
      showToast(`已将「${designName}」导入创作页 ${alignNote}`, 3400);
    },
  });

  try {
    const data = await fetchModels(false);
    populateModelSelects(data);
    syncFormFromState();
    await refreshTelemetry();
  } catch (err) {
    showToast(err.message || '无法连接到 cMOSS 服务端', 4500);
  }
}

boot();
