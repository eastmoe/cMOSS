import {
  cancelGeneration,
  polishPrompt,
  submitGeneration,
  subscribeJobEvents,
} from './api.js';
import { openLoraInfoCard } from './lora_picker.js';
import {
  alignResolution32,
  analyzeChinesePromptRisk,
  computeResolutionFromRatioAndMP,
  DEFAULT_SAMPLING,
  matchClosestRatio,
  state,
} from './state.js';

const MAX_REFS = 4;
const PREF_KEY_PREFIX = 'cmoss_edit_lora_pref_';

let callbacks = {
  switchView: null,
  showToast: null,
  syncInspectorToggleUI: null,
  refreshGallery: null,
  updateJobTopbar: null,
};

let activeEditTurn = null;
let stackStyleLoras = false;
let initialized = false;

function el(id) {
  return document.getElementById(id);
}

function readPref(purpose) {
  try {
    const raw = window.localStorage.getItem(PREF_KEY_PREFIX + purpose);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function savePref(purpose) {
  try {
    window.localStorage.setItem(
      PREF_KEY_PREFIX + purpose,
      JSON.stringify({
        loraId: state.edit.loraId,
        loraSource: state.edit.loraSource,
        loraStrength: state.edit.loraStrength,
        editFormat: state.edit.editFormat,
      })
    );
  } catch {
    // Ignore storage errors
  }
}

function findLoraItem(id, source) {
  if (!id || source === 'none') return null;
  if (source === 'regular') {
    return (state.models.loras || []).find((x) => x.id === id) || null;
  }
  return (state.models.edit_loras || []).find((x) => x.id === id) || null;
}

function autoSelectLoraForPurpose(purpose, force = false) {
  const editLoras = state.models.edit_loras || [];
  const regularLoras = state.models.loras || [];

  if (!force && state.edit.loraId) {
    if (findLoraItem(state.edit.loraId, state.edit.loraSource)) {
      return;
    }
  }

  const saved = readPref(purpose);
  if (saved) {
    if (saved.loraSource === 'none') {
      state.edit.loraId = '';
      state.edit.loraSource = 'none';
      state.edit.loraStrength = Number.isFinite(Number(saved.loraStrength)) ? Number(saved.loraStrength) : 1.0;
      state.edit.editFormat = saved.editFormat || 'auto';
      return;
    }
    const hit = findLoraItem(saved.loraId, saved.loraSource || 'edit');
    if (hit) {
      state.edit.loraId = hit.id;
      state.edit.loraSource = saved.loraSource || 'edit';
      state.edit.loraStrength = Number.isFinite(Number(saved.loraStrength))
        ? Number(saved.loraStrength)
        : (hit.default_strength ?? 1.0);
      state.edit.editFormat = saved.editFormat || 'auto';
      return;
    }
  }

  let chosen = null;
  if (purpose === 'reference') {
    chosen =
      editLoras.find((x) => x.category === 'reference') ||
      editLoras.find((x) => x.is_default) ||
      editLoras[0] ||
      null;
  } else {
    chosen =
      editLoras.find((x) => x.is_default) ||
      editLoras.find((x) => x.category === 'edit') ||
      editLoras[0] ||
      null;
  }

  if (chosen) {
    state.edit.loraId = chosen.id;
    state.edit.loraSource = 'edit';
    state.edit.loraStrength = chosen.default_strength ?? 1.0;
    state.edit.editFormat = 'auto';
  } else if (regularLoras.length === 0 || purpose !== 'custom') {
    state.edit.loraId = '';
    state.edit.loraSource = 'none';
    state.edit.loraStrength = 1.0;
  }
}

function getActiveLoraLabel() {
  if (state.edit.loraSource === 'none' || !state.edit.loraId) {
    return '不使用编辑 LoRA';
  }
  const item = findLoraItem(state.edit.loraId, state.edit.loraSource);
  const name = item ? (item.display_name || item.name || item.id) : state.edit.loraId;
  const shortName = name.length > 20 ? `${name.slice(0, 18)}…` : name;
  return `${shortName} · ${Number(state.edit.loraStrength).toFixed(2)}`;
}

function updateEditEmptyAndMissingState() {
  const empty = el('edit-empty-state');
  const turns = el('edit-turns');
  const missingCard = el('edit-missing-lora-card');
  const hasTurns = state.edit.turns.length > 0;
  if (empty) empty.classList.toggle('is-hidden', hasTurns);
  if (turns) turns.classList.toggle('is-hidden', !hasTurns);
  if (missingCard) {
    const noEditLoras = (state.models.edit_loras || []).length === 0;
    missingCard.classList.toggle('is-hidden', !noEditLoras);
  }
}

function renderEditLoraPillAndPopover() {
  const pillLabel = el('edit-lora-pill-label');
  const pillBtn = el('btn-edit-lora-pill');
  if (pillLabel) pillLabel.textContent = getActiveLoraLabel();
  if (pillBtn) {
    pillBtn.classList.toggle('is-none', state.edit.loraSource === 'none' || !state.edit.loraId);
  }

  const rngStr = el('rng-edit-lora-strength');
  const numStr = el('num-edit-lora-strength');
  const selFmt = el('sel-edit-format');
  if (rngStr) rngStr.value = String(state.edit.loraStrength);
  if (numStr) numStr.value = Number(state.edit.loraStrength).toFixed(2);
  if (selFmt) selFmt.value = state.edit.editFormat || 'auto';

  const list = el('edit-lora-list');
  if (!list) return;
  list.innerHTML = '';

  const appendRow = (item, source, badgeText = '') => {
    const row = document.createElement('div');
    const selected = state.edit.loraSource === source && state.edit.loraId === (item ? item.id : '');
    row.className = 'edit-lora-option' + (selected ? ' is-selected' : '');

    const mainBtn = document.createElement('button');
    mainBtn.type = 'button';
    mainBtn.className = 'edit-lora-option-btn';

    const title = document.createElement('span');
    title.className = 'edit-lora-option-title';
    title.textContent = item ? (item.display_name || item.name || item.id) : '不使用编辑 LoRA（纯提示词 / 底模参考）';

    const sub = document.createElement('span');
    sub.className = 'edit-lora-option-sub';
    if (!item) {
      sub.textContent = '仅编码参考图而不挂载额外 LoRA';
    } else {
      const parts = [];
      if (badgeText) parts.push(badgeText);
      if (item.edit_format) parts.push(item.edit_format);
      if (item.folder) parts.push(item.folder);
      sub.textContent = parts.join(' · ') || item.id;
    }

    mainBtn.append(title, sub);
    mainBtn.addEventListener('click', () => {
      if (!item) {
        state.edit.loraId = '';
        state.edit.loraSource = 'none';
      } else {
        state.edit.loraId = item.id;
        state.edit.loraSource = source;
        if (item.default_strength !== undefined) {
          state.edit.loraStrength = Number(item.default_strength);
        }
      }
      savePref(state.edit.purpose);
      renderEditLoraPillAndPopover();
      el('edit-lora-popover')?.classList.add('is-hidden');
    });
    row.appendChild(mainBtn);

    if (item && item.has_info) {
      const infoBtn = document.createElement('button');
      infoBtn.type = 'button';
      infoBtn.className = 'icon-btn edit-lora-info-btn';
      infoBtn.title = '查看 LoRA 资料';
      infoBtn.textContent = 'ⓘ';
      infoBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        openLoraInfoCard(item, infoBtn);
      });
      row.appendChild(infoBtn);
    }

    list.appendChild(row);
  };

  const editLoras = state.models.edit_loras || [];
  const regularLoras = state.models.loras || [];

  if (editLoras.length > 0) {
    const groups = [
      { key: 'edit', label: '图像编辑 (Edit)' },
      { key: 'reference', label: '主体 / 参考 (Reference)' },
      { key: 'control', label: '控制 (Control)' },
      { key: 'custom', label: '其他编辑 LoRA' },
    ];
    for (const g of groups) {
      const items = editLoras.filter((x) => (x.category || 'custom') === g.key);
      if (items.length === 0) continue;
      const hdr = document.createElement('div');
      hdr.className = 'edit-lora-group-title';
      hdr.textContent = g.label;
      list.appendChild(hdr);
      for (const item of items) {
        appendRow(item, 'edit', item.is_default ? '默认' : '');
      }
    }
  }

  if (regularLoras.length > 0) {
    const hdr = document.createElement('div');
    hdr.className = 'edit-lora-group-title';
    hdr.textContent = '从常规 LoRA 目录选用';
    list.appendChild(hdr);
    for (const item of regularLoras) {
      appendRow(item, 'regular', '常规目录');
    }
  }

  const noneHdr = document.createElement('div');
  noneHdr.className = 'edit-lora-group-title';
  noneHdr.textContent = '无 LoRA';
  list.appendChild(noneHdr);
  appendRow(null, 'none');
}

function renderRefStrip() {
  const strip = el('edit-ref-strip');
  const addBtn = el('btn-edit-add-ref');
  const badge = el('edit-ref-count-badge');
  if (!strip || !addBtn) return;

  strip.querySelectorAll('.edit-ref-chip').forEach((n) => n.remove());

  state.edit.pendingRefs.forEach((ref, idx) => {
    const chip = document.createElement('div');
    chip.className = 'edit-ref-chip';

    const img = document.createElement('img');
    img.src = ref.previewUrl;
    img.alt = ref.name || `参考图 ${idx + 1}`;

    const tag = document.createElement('span');
    tag.className = 'edit-ref-idx tabular-nums';
    tag.textContent = `#${idx + 1}`;

    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'edit-ref-remove';
    rm.title = '移除此参考图';
    rm.textContent = '×';
    rm.addEventListener('click', () => {
      state.edit.pendingRefs.splice(idx, 1);
      renderRefStrip();
      updateEditResBadge();
    });

    chip.append(img, tag, rm);
    strip.insertBefore(chip, addBtn);
  });

  addBtn.classList.toggle('is-hidden', state.edit.pendingRefs.length >= MAX_REFS);
  if (badge) {
    badge.textContent = `${state.edit.pendingRefs.length}/${MAX_REFS} 参考图`;
  }
}

function readImageFileAsRef(file) {
  return new Promise((resolve, reject) => {
    if (!file || !file.type.startsWith('image/')) {
      reject(new Error('仅支持 PNG / JPEG / WebP / BMP 图片文件'));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || '');
      const img = new Image();
      img.onload = () => {
        resolve({
          id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          name: file.name || 'clipboard.png',
          previewUrl: dataUrl,
          dataUrl,
          galleryId: '',
          width: img.naturalWidth || 1024,
          height: img.naturalHeight || 1024,
        });
      };
      img.onerror = () => reject(new Error(`无法解析图片: ${file.name || 'image'}`));
      img.src = dataUrl;
    };
    reader.onerror = () => reject(new Error(`读取文件失败: ${file.name || 'image'}`));
    reader.readAsDataURL(file);
  });
}

async function addRefFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f && f.type.startsWith('image/'));
  if (files.length === 0) return;

  for (const file of files) {
    if (state.edit.pendingRefs.length >= MAX_REFS) {
      callbacks.showToast?.(`最多支持 ${MAX_REFS} 张参考图`);
      break;
    }
    try {
      const ref = await readImageFileAsRef(file);
      state.edit.pendingRefs.push(ref);
    } catch (err) {
      callbacks.showToast?.(err.message || '图片读取失败', 3200);
    }
  }
  renderRefStrip();
  updateEditResBadge();
}

function updateEditResBadge() {
  const badge = el('edit-aligned-res-badge');
  const manualWrap = el('edit-res-manual-wrap');
  if (manualWrap) {
    manualWrap.classList.toggle('is-hidden', state.edit.followRefResolution);
  }
  if (!badge) return;
  if (state.edit.followRefResolution) {
    const first = state.edit.pendingRefs[0];
    if (first && first.width > 0 && first.height > 0) {
      const area = first.width * first.height;
      const scale = area > 1024 * 1024 ? Math.sqrt((1024 * 1024) / area) : 1.0;
      const w = alignResolution32(Math.round(first.width * scale));
      const h = alignResolution32(Math.round(first.height * scale));
      badge.textContent = `跟随参考图 · ${w}×${h}`;
    } else {
      badge.textContent = '跟随参考图';
    }
  } else {
    badge.textContent = `${state.edit.params.width} × ${state.edit.params.height}`;
  }
}

function syncEditResolutionUI() {
  const p = state.edit.params;
  const numW = el('num-edit-width');
  const numH = el('num-edit-height');
  const numMp = el('num-edit-mp');
  const rngMp = el('rng-edit-mp');
  if (numW) numW.value = String(p.width);
  if (numH) numH.value = String(p.height);
  if (numMp) numMp.value = Number(p.megapixels).toFixed(2);
  if (rngMp) rngMp.value = String(p.megapixels);
  document.querySelectorAll('#edit-ratio-presets .ratio-chip').forEach((c) => {
    c.classList.toggle('is-active', c.dataset.ratio === p.aspect_ratio);
  });
  updateEditResBadge();
}

function buildComparisonSlider(beforeUrl, afterUrl) {
  const wrap = document.createElement('div');
  wrap.className = 'edit-compare-wrap';

  const afterImg = document.createElement('img');
  afterImg.className = 'edit-compare-img edit-compare-after';
  afterImg.src = afterUrl;
  afterImg.alt = '编辑后';

  const beforeClip = document.createElement('div');
  beforeClip.className = 'edit-compare-before-clip';
  const beforeImg = document.createElement('img');
  beforeImg.className = 'edit-compare-img';
  beforeImg.src = beforeUrl;
  beforeImg.alt = '编辑前';
  beforeClip.appendChild(beforeImg);

  const divider = document.createElement('div');
  divider.className = 'edit-compare-divider';

  const slider = document.createElement('input');
  slider.type = 'range';
  slider.min = '0';
  slider.max = '100';
  slider.value = '50';
  slider.className = 'edit-compare-range';
  slider.setAttribute('aria-label', '拖动对比编辑前后');

  const applyPos = (pct) => {
    beforeClip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    divider.style.left = `${pct}%`;
  };
  applyPos(50);
  slider.addEventListener('input', () => applyPos(Number(slider.value)));

  const lblBefore = document.createElement('span');
  lblBefore.className = 'edit-compare-tag is-left';
  lblBefore.textContent = '原图';

  const lblAfter = document.createElement('span');
  lblAfter.className = 'edit-compare-tag is-right';
  lblAfter.textContent = '结果';

  wrap.append(afterImg, beforeClip, divider, lblBefore, lblAfter, slider);
  return wrap;
}

function renderTurns() {
  updateEditEmptyAndMissingState();
  const container = el('edit-turns');
  if (!container) return;
  container.innerHTML = '';

  for (const turn of state.edit.turns) {
    const turnEl = document.createElement('div');
    turnEl.className = 'edit-turn';

    // User bubble
    const userBubble = document.createElement('div');
    userBubble.className = 'edit-user-bubble';
    if (turn.refs && turn.refs.length > 0) {
      const refsRow = document.createElement('div');
      refsRow.className = 'edit-turn-refs';
      turn.refs.forEach((r, idx) => {
        const thumb = document.createElement('div');
        thumb.className = 'edit-turn-ref-thumb';
        const img = document.createElement('img');
        img.src = r.previewUrl;
        img.alt = `参考图 #${idx + 1}`;
        const badge = document.createElement('span');
        badge.textContent = `#${idx + 1}`;
        thumb.append(img, badge);
        refsRow.appendChild(thumb);
      });
      userBubble.appendChild(refsRow);
    }
    const promptP = document.createElement('div');
    promptP.className = 'edit-user-prompt';
    promptP.textContent = turn.prompt;
    userBubble.appendChild(promptP);

    const metaSpan = document.createElement('div');
    metaSpan.className = 'edit-user-meta';
    metaSpan.textContent = turn.loraLabel || '';
    userBubble.appendChild(metaSpan);

    // Assistant result card
    const card = document.createElement('div');
    card.className = 'lg-regular edit-assistant-card';

    if (turn.status === 'running') {
      const statusRow = document.createElement('div');
      statusRow.className = 'edit-card-status';
      const pct = turn.totalSteps > 0 ? Math.round((turn.step / turn.totalSteps) * 100) : 0;
      const label = turn.cancelRequested ? '正在停止…' : turn.stageLabel;
      statusRow.textContent = turn.step > 0 ? `${label} · ${turn.step}/${turn.totalSteps} · ${pct}%` : label;
      card.appendChild(statusRow);

      const barWrap = document.createElement('div');
      barWrap.className = 'edit-progress-track';
      barWrap.setAttribute('role', 'progressbar');
      barWrap.setAttribute('aria-label', '编辑进度');
      if (turn.step > 0) barWrap.setAttribute('aria-valuenow', String(pct));
      const barFill = document.createElement('div');
      barFill.className = 'edit-progress-fill';
      barFill.style.width = `${pct}%`;
      barWrap.appendChild(barFill);
      card.appendChild(barWrap);

      if (turn.previewUrl) {
        const pImg = document.createElement('img');
        pImg.className = 'edit-result-img is-preview';
        pImg.src = turn.previewUrl;
        pImg.alt = '实时预览';
        card.appendChild(pImg);
      }
    } else if (turn.status === 'error' || turn.status === 'cancelled') {
      const errBox = document.createElement('div');
      errBox.className = 'edit-card-error';
      errBox.textContent = turn.status === 'cancelled' ? '已取消生成' : `生成失败：${turn.error || '未知错误'}`;
      card.appendChild(errBox);
    } else if (turn.status === 'done' && turn.resultUrl) {
      if (turn.showCompare && turn.refs && turn.refs[0]) {
        card.appendChild(buildComparisonSlider(turn.refs[0].previewUrl, turn.resultUrl));
      } else {
        const resImg = document.createElement('img');
        resImg.className = 'edit-result-img';
        resImg.src = turn.resultUrl;
        resImg.alt = turn.filename || '编辑结果';
        card.appendChild(resImg);
      }

      const footer = document.createElement('div');
      footer.className = 'edit-card-footer';

      const info = document.createElement('span');
      info.className = 'edit-card-dims tabular-nums';
      const sec = turn.meta?.timings_ms?.total ? ` · ${(turn.meta.timings_ms.total / 1000).toFixed(1)}s` : '';
      info.textContent = `${turn.width || '-'} × ${turn.height || '-'}${sec}`;

      const actions = document.createElement('div');
      actions.className = 'edit-card-actions';

      const contBtn = document.createElement('button');
      contBtn.type = 'button';
      contBtn.className = 'lg-tinted lg-capsule edit-card-primary-btn';
      contBtn.textContent = '继续编辑';
      contBtn.addEventListener('click', () => {
        state.edit.pendingRefs = [{
          id: `${Date.now()}_cont`,
          name: turn.filename || 'result.png',
          previewUrl: turn.resultUrl,
          dataUrl: '',
          galleryId: turn.filename || '',
          width: turn.width || 1024,
          height: turn.height || 1024,
        }];
        renderRefStrip();
        updateEditResBadge();
        el('edit-prompt')?.focus();
        callbacks.showToast?.('已将结果设为下一轮参考图 #1');
      });
      actions.appendChild(contBtn);

      if (turn.refs && turn.refs[0]) {
        const cmpBtn = document.createElement('button');
        cmpBtn.type = 'button';
        cmpBtn.className = 'solid-compact-btn';
        cmpBtn.textContent = turn.showCompare ? '退出对比' : '前后对比';
        cmpBtn.addEventListener('click', () => {
          turn.showCompare = !turn.showCompare;
          renderTurns();
        });
        actions.appendChild(cmpBtn);
      }

      const dlLink = document.createElement('a');
      dlLink.className = 'solid-compact-btn';
      dlLink.href = turn.resultUrl;
      dlLink.download = turn.filename || 'cmoss_edit.png';
      dlLink.textContent = '下载';
      actions.appendChild(dlLink);

      footer.append(info, actions);
      card.appendChild(footer);
    }

    turnEl.append(userBubble, card);
    container.appendChild(turnEl);
  }

  const thread = el('edit-thread');
  if (thread) {
    requestAnimationFrame(() => {
      thread.scrollTop = thread.scrollHeight;
    });
  }
}

function updateSendButtonState() {
  const btn = el('btn-edit-send');
  const lbl = el('edit-send-label');
  if (!btn || !lbl) return;
  btn.disabled = Boolean(activeEditTurn?.cancelRequested);
  btn.classList.toggle('is-danger', Boolean(activeEditTurn));
  btn.title = activeEditTurn ? '停止编辑' : '开始编辑 (Ctrl+Enter)';
  lbl.textContent = activeEditTurn?.cancelRequested ? '正在停止…' : activeEditTurn ? '停止' : '发送';
}

async function requestEditCancellation(turn) {
  try {
    const { cancelled } = await cancelGeneration(turn.jobId);
    if (!cancelled) throw new Error('任务已结束或已无法取消');
  } catch (err) {
    if (activeEditTurn !== turn) return;
    turn.cancelRequested = false;
    updateSendButtonState();
    renderTurns();
    callbacks.showToast?.(err.message || '停止编辑失败，请重试');
  }
}

async function handleSendOrStop() {
  if (activeEditTurn) {
    const turn = activeEditTurn;
    if (turn.cancelRequested) return;
    turn.cancelRequested = true;
    updateSendButtonState();
    renderTurns();
    if (turn.jobId) await requestEditCancellation(turn);
    return;
  }
  if (state.job.active) {
    callbacks.showToast?.('当前已有生成任务正在运行，请等待完成');
    return;
  }

  const promptEl = el('edit-prompt');
  const promptText = String(promptEl?.value || '').trim();
  if (!promptText) {
    callbacks.showToast?.('请输入编辑指令或生成提示词');
    promptEl?.focus();
    return;
  }

  const ditSel = el('sel-edit-dit')?.value || state.params.dit_model;
  const teSel = el('sel-edit-te')?.value || state.params.te_model;
  const vaeSel = el('sel-edit-vae')?.value || state.params.vae_model;
  if (!ditSel || !teSel || !vaeSel) {
    callbacks.showToast?.('模型未就绪，请检查模型配置');
    return;
  }

  const refsCopy = state.edit.pendingRefs.map((r) => ({ ...r }));
  const turn = {
    id: `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    prompt: promptText,
    refs: refsCopy,
    purpose: state.edit.purpose,
    loraLabel: getActiveLoraLabel(),
    status: 'running',
    stageLabel: '正在提交任务…',
    jobId: null,
    cancelRequested: false,
    step: 0,
    totalSteps: state.edit.params.steps,
    previewUrl: '',
    resultUrl: '',
    filename: '',
    width: state.edit.params.width,
    height: state.edit.params.height,
    meta: null,
    error: '',
    showCompare: false,
  };

  activeEditTurn = turn;
  state.job.active = true;
  state.job.job_id = null;
  state.edit.turns.push(turn);
  if (promptEl) promptEl.value = '';
  updatePromptCjkWarningEdit('');
  updateSendButtonState();
  renderTurns();

  const ep = state.edit.params;
  const payload = {
    mode: 'edit',
    edit_purpose: state.edit.purpose,
    edit_format: state.edit.editFormat || 'auto',
    follow_ref_resolution: Boolean(state.edit.followRefResolution),
    positive_prompt: promptText,
    quality_prompt: ep.use_dual_cfg ? ep.quality_prompt : '',
    negative_prompt: ep.negative_prompt,
    dit_model: ditSel,
    te_model: teSel,
    vae_model: vaeSel,
    width: ep.width,
    height: ep.height,
    steps: ep.steps,
    cfg_desc: ep.cfg_desc,
    cfg_qual: ep.cfg_qual,
    use_dual_cfg: ep.use_dual_cfg,
    dual_cfg_style: ep.dual_cfg_style,
    sampler: ep.sampler,
    scheduler: ep.scheduler,
    skip_layers: [...ep.skip_layers],
    seed: ep.seedLocked ? ep.seed : -1,
    vae_precision: state.params.vae_precision,
    host_model_policy: state.params.host_model_policy,
    cuda_graph: state.params.cuda_graph,
    tiled_vae: state.params.tiled_vae,
    live_preview: state.params.live_preview,
    reference_images: refsCopy.map((r) => (r.galleryId ? { gallery_id: r.galleryId } : { data_url: r.dataUrl })),
    loras: stackStyleLoras ? state.params.loras.map((l) => ({ id: l.id, strength: l.strength })) : [],
  };

  if (state.edit.loraSource !== 'none' && state.edit.loraId) {
    payload.edit_lora = {
      id: state.edit.loraId,
      strength: Number(state.edit.loraStrength),
      from_regular_loras: state.edit.loraSource === 'regular',
    };
  }

  const finishTurn = (status, error = '') => {
    activeEditTurn = null;
    state.job.active = false;
    state.job.job_id = null;
    turn.status = status;
    turn.error = error;
    updateSendButtonState();
    renderTurns();
  };

  try {
    const res = await submitGeneration(payload);
    turn.jobId = state.job.job_id = res.job_id;
    turn.width = res.aligned_width || turn.width;
    turn.height = res.aligned_height || turn.height;
    turn.stageLabel = '等待任务开始';
    renderTurns();

    subscribeJobEvents(turn.jobId, {
      onQueued: () => {
        turn.stageLabel = '等待任务开始';
        renderTurns();
      },
      onStageChange: (d) => {
        turn.stageLabel = d.stage === 'sampling' ? '正在采样去噪' : d.label || d.detail || '处理中';
        renderTurns();
      },
      onStepProgress: (d) => {
        turn.step = d.step;
        turn.totalSteps = d.total_steps;
        turn.stageLabel = '正在采样去噪';
        if (d.preview_data_url) turn.previewUrl = d.preview_data_url;
        renderTurns();
      },
      onReconnecting: () => {
        turn.stageLabel = '正在重新连接任务进度…';
        renderTurns();
      },
      onCompleted: (d) => {
        turn.resultUrl = d.image_url;
        turn.filename = d.id?.split('/').pop();
        turn.width = d.width;
        turn.height = d.height;
        turn.meta = d.meta;
        if (d.seed !== undefined && ep.seedLocked) {
          ep.seed = Number(d.seed);
          const seedEl = el('num-edit-seed');
          if (seedEl) seedEl.value = String(ep.seed);
        }
        finishTurn('done');
        callbacks.refreshGallery?.();
      },
      onCancelled: () => finishTurn('cancelled'),
      onError: (d) => finishTurn('error', d.message || '任务进度连接中断'),
    });
    if (turn.cancelRequested) await requestEditCancellation(turn);
  } catch (err) {
    finishTurn('error', err.message || '提交任务失败');
  }
}

function updatePromptCjkWarningEdit(text) {
  const warn = el('edit-cjk-warning');
  const polishBtn = el('btn-edit-cjk-polish');
  if (!warn) return;
  const risky = analyzeChinesePromptRisk(text).risky;
  warn.classList.toggle('is-hidden', !risky);
  if (polishBtn) {
    polishBtn.classList.toggle('is-hidden', !risky || !state.aiPolish.enabled);
  }
}

export function renderEditInspectorVisibility() {
  document.body.classList.toggle('edit-inspector-open', Boolean(state.editInspectorOpen));
  const btn = el('btn-edit-params-toggle');
  if (btn) {
    btn.setAttribute('aria-expanded', state.editInspectorOpen ? 'true' : 'false');
    btn.classList.toggle('is-active', Boolean(state.editInspectorOpen));
  }
}

export function syncEditModels() {
  const fill = (id, items, currentVal, defVal) => {
    const sel = el(id);
    if (!sel) return;
    sel.innerHTML = '';
    for (const item of items || []) {
      const opt = document.createElement('option');
      opt.value = item.id;
      opt.textContent = item.name;
      sel.appendChild(opt);
    }
    const target = (items || []).some((x) => x.id === currentVal) ? currentVal : (defVal || items?.[0]?.id || '');
    sel.value = target;
  };
  fill('sel-edit-dit', state.models.dits, state.params.dit_model, state.models.defaults?.dit_id);
  fill('sel-edit-te', state.models.text_encoders, state.params.te_model, state.models.defaults?.te_id);
  fill('sel-edit-vae', state.models.vaes, state.params.vae_model, state.models.defaults?.vae_id);

  autoSelectLoraForPurpose(state.edit.purpose, false);
  renderEditLoraPillAndPopover();
  updateEditEmptyAndMissingState();

  const polishBtn = el('btn-edit-polish');
  if (polishBtn) polishBtn.classList.toggle('is-hidden', !state.aiPolish.enabled);

  const summary = el('edit-style-loras-summary');
  if (summary) {
    summary.textContent = state.params.loras.length > 0
      ? `将额外叠加 ${state.params.loras.length} 个风格 LoRA`
      : '当前风格 LoRA 栈为空';
  }
}

export function sendImageToEdit({ imageUrl, galleryId = '', name = 'reference.png', width = 1024, height = 1024 }) {
  if (!imageUrl) return;
  if (state.edit.pendingRefs.length >= MAX_REFS) {
    state.edit.pendingRefs.shift();
  }
  state.edit.pendingRefs.unshift({
    id: `${Date.now()}_handoff`,
    name,
    previewUrl: imageUrl,
    dataUrl: imageUrl.startsWith('data:') ? imageUrl : '',
    galleryId,
    width: width || 1024,
    height: height || 1024,
  });
  renderRefStrip();
  updateEditResBadge();
  callbacks.switchView?.('edit');
  requestAnimationFrame(() => el('edit-prompt')?.focus());
}

export function initEditStudio(opts = {}) {
  callbacks = { ...callbacks, ...opts };
  if (initialized) return;
  initialized = true;

  renderEditInspectorVisibility();
  renderRefStrip();
  syncEditResolutionUI();
  updateEditEmptyAndMissingState();

  // Purpose segmented switch
  document.querySelectorAll('#edit-purpose-group .edit-purpose-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const purpose = btn.dataset.purpose || 'edit';
      state.edit.purpose = purpose;
      document.querySelectorAll('#edit-purpose-group .edit-purpose-btn').forEach((b) => {
        b.classList.toggle('is-active', b.dataset.purpose === purpose);
      });
      autoSelectLoraForPurpose(purpose, true);
      renderEditLoraPillAndPopover();
    });
  });

  // Popover toggle
  const pop = el('edit-lora-popover');
  const pill = el('btn-edit-lora-pill');
  pill?.addEventListener('click', (e) => {
    e.stopPropagation();
    renderEditLoraPillAndPopover();
    pop?.classList.toggle('is-hidden');
  });
  el('btn-edit-lora-pop-close')?.addEventListener('click', () => pop?.classList.add('is-hidden'));
  document.addEventListener('click', (e) => {
    if (pop && !pop.classList.contains('is-hidden') && !pop.contains(e.target) && !pill?.contains(e.target)) {
      pop.classList.add('is-hidden');
    }
  });

  // Strength & format
  const syncStrength = (val) => {
    const v = Math.max(-2, Math.min(2, Number(val) || 0));
    state.edit.loraStrength = v;
    if (el('rng-edit-lora-strength')) el('rng-edit-lora-strength').value = String(v);
    if (el('num-edit-lora-strength')) el('num-edit-lora-strength').value = v.toFixed(2);
    if (el('edit-lora-pill-label')) el('edit-lora-pill-label').textContent = getActiveLoraLabel();
    savePref(state.edit.purpose);
  };
  el('rng-edit-lora-strength')?.addEventListener('input', (e) => syncStrength(e.target.value));
  el('num-edit-lora-strength')?.addEventListener('change', (e) => syncStrength(e.target.value));
  el('sel-edit-format')?.addEventListener('change', (e) => {
    state.edit.editFormat = e.target.value || 'auto';
    savePref(state.edit.purpose);
  });

  // Params drawer toggle
  el('btn-edit-params-toggle')?.addEventListener('click', () => {
    state.editInspectorOpen = !state.editInspectorOpen;
    renderEditInspectorVisibility();
    callbacks.syncInspectorToggleUI?.();
  });

  // Ref upload, drag-drop & paste
  const refInput = el('edit-ref-input');
  el('btn-edit-add-ref')?.addEventListener('click', () => refInput?.click());
  el('btn-edit-empty-upload')?.addEventListener('click', () => refInput?.click());
  refInput?.addEventListener('change', async (e) => {
    await addRefFiles(e.target.files);
    refInput.value = '';
  });

  const stage = el('edit-stage');
  stage?.addEventListener('dragover', (e) => {
    e.preventDefault();
    el('edit-composer')?.classList.add('is-drag-over');
  });
  stage?.addEventListener('dragleave', (e) => {
    if (!stage.contains(e.relatedTarget)) {
      el('edit-composer')?.classList.remove('is-drag-over');
    }
  });
  stage?.addEventListener('drop', async (e) => {
    e.preventDefault();
    el('edit-composer')?.classList.remove('is-drag-over');
    if (e.dataTransfer?.files?.length) {
      await addRefFiles(e.dataTransfer.files);
    }
  });

  document.addEventListener('paste', async (e) => {
    if (state.view !== 'edit') return;
    const items = Array.from(e.clipboardData?.items || []);
    const imgFiles = items.filter((it) => it.type.startsWith('image/')).map((it) => it.getAsFile()).filter(Boolean);
    if (imgFiles.length > 0) {
      e.preventDefault();
      await addRefFiles(imgFiles);
    }
  });

  // Starter chips
  document.querySelectorAll('#edit-starter-chips .starter-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const promptEl = el('edit-prompt');
      if (promptEl) {
        promptEl.value = chip.dataset.prompt || '';
        updatePromptCjkWarningEdit(promptEl.value);
        promptEl.focus();
      }
    });
  });

  // Prompt input, CJK check, AI polish & Ctrl+Enter
  const promptEl = el('edit-prompt');
  promptEl?.addEventListener('input', () => updatePromptCjkWarningEdit(promptEl.value));
  promptEl?.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      handleSendOrStop();
    }
  });

  const runPolish = async () => {
    if (!promptEl || !state.aiPolish.enabled) return;
    const raw = promptEl.value.trim();
    if (!raw) {
      callbacks.showToast?.('请先输入需要润色的编辑指令');
      return;
    }
    const btn = el('btn-edit-polish');
    if (btn) btn.disabled = true;
    try {
      const res = await polishPrompt({ prompt: raw, field_type: 'positive' });
      if (res?.polished_prompt) {
        promptEl.value = res.polished_prompt;
        updatePromptCjkWarningEdit(promptEl.value);
        callbacks.showToast?.('AI 润色完成');
      }
    } catch (err) {
      callbacks.showToast?.(err.message || 'AI 润色失败', 3500);
    } finally {
      if (btn) btn.disabled = false;
    }
  };
  el('btn-edit-polish')?.addEventListener('click', runPolish);
  el('btn-edit-cjk-polish')?.addEventListener('click', runPolish);
  el('btn-edit-send')?.addEventListener('click', handleSendOrStop);

  // Inspector controls
  el('chk-edit-follow-ref')?.addEventListener('change', (e) => {
    state.edit.followRefResolution = e.target.checked;
    updateEditResBadge();
  });

  document.querySelectorAll('#edit-ratio-presets .ratio-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const ep = state.edit.params;
      ep.aspect_ratio = chip.dataset.ratio || '1:1';
      const dims = computeResolutionFromRatioAndMP(ep.aspect_ratio, ep.megapixels);
      ep.width = dims.width;
      ep.height = dims.height;
      syncEditResolutionUI();
    });
  });

  const updateMp = (val) => {
    const ep = state.edit.params;
    ep.megapixels = Math.max(0.25, Math.min(16, Number(val) || 1.0));
    const ratio = ep.aspect_ratio === 'custom' ? `${ep.width}:${ep.height}` : ep.aspect_ratio;
    const dims = computeResolutionFromRatioAndMP(ratio, ep.megapixels);
    ep.width = dims.width;
    ep.height = dims.height;
    syncEditResolutionUI();
  };
  el('rng-edit-mp')?.addEventListener('input', (e) => updateMp(e.target.value));
  el('num-edit-mp')?.addEventListener('change', (e) => updateMp(e.target.value));

  const updateWh = () => {
    const ep = state.edit.params;
    ep.width = alignResolution32(el('num-edit-width')?.value);
    ep.height = alignResolution32(el('num-edit-height')?.value);
    ep.megapixels = Number(((ep.width * ep.height) / (1024 * 1024)).toFixed(2));
    ep.aspect_ratio = matchClosestRatio(ep.width, ep.height);
    syncEditResolutionUI();
  };
  el('num-edit-width')?.addEventListener('change', updateWh);
  el('num-edit-height')?.addEventListener('change', updateWh);

  const bindPair = (rngId, numId, onVal) => {
    el(rngId)?.addEventListener('input', (e) => {
      if (el(numId)) el(numId).value = e.target.value;
      onVal(Number(e.target.value));
    });
    el(numId)?.addEventListener('change', (e) => {
      if (el(rngId)) el(rngId).value = e.target.value;
      onVal(Number(e.target.value));
    });
  };
  bindPair('rng-edit-steps', 'num-edit-steps', (v) => {
    state.edit.params.steps = Math.max(1, Math.min(100, Math.round(v) || DEFAULT_SAMPLING.steps));
  });
  bindPair('rng-edit-cfg', 'num-edit-cfg', (v) => { state.edit.params.cfg_desc = Math.max(0, Math.min(20, v || 0)); });
  bindPair('rng-edit-cfg-qual', 'num-edit-cfg-qual', (v) => { state.edit.params.cfg_qual = Math.max(0, Math.min(20, v || 0)); });

  el('chk-edit-dual-cfg')?.addEventListener('change', (e) => {
    state.edit.params.use_dual_cfg = e.target.checked;
    el('edit-dual-cfg-wrap')?.classList.toggle('is-hidden', !e.target.checked);
  });
  el('sel-edit-dual-style')?.addEventListener('change', (e) => { state.edit.params.dual_cfg_style = e.target.value; });
  el('txt-edit-quality')?.addEventListener('input', (e) => { state.edit.params.quality_prompt = e.target.value; });
  el('txt-edit-negative')?.addEventListener('input', (e) => { state.edit.params.negative_prompt = e.target.value; });
  el('sel-edit-sampler')?.addEventListener('change', (e) => { state.edit.params.sampler = e.target.value; });
  el('sel-edit-scheduler')?.addEventListener('change', (e) => { state.edit.params.scheduler = e.target.value; });
  el('num-edit-seed')?.addEventListener('change', (e) => { state.edit.params.seed = Number(e.target.value); });
  el('chk-edit-seed-lock')?.addEventListener('change', (e) => { state.edit.params.seedLocked = e.target.checked; });
  el('btn-edit-seed-random')?.addEventListener('click', () => {
    state.edit.params.seed = -1;
    if (el('num-edit-seed')) el('num-edit-seed').value = '-1';
  });
  el('chk-edit-stack-style-loras')?.addEventListener('change', (e) => {
    stackStyleLoras = e.target.checked;
  });
}
