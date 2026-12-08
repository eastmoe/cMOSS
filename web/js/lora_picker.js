import { fetchLoraInfoText } from './api.js';
import { state } from './state.js';

const infoState = {
  initialized: false,
  onToast: null,
  activeLora: null,
  activeFile: null,
  activeCardEl: null,
  expanded: false,
  loadToken: 0,
  currentTxt: '',
};

function getInfoEls() {
  return {
    backdrop: document.getElementById('lora-info-backdrop'),
    card: document.getElementById('lora-info-card'),
    title: document.getElementById('lora-info-title'),
    tabs: document.getElementById('lora-info-type-tabs'),
    copyBtn: document.getElementById('btn-lora-info-copy'),
    openTabBtn: document.getElementById('btn-lora-info-open-tab'),
    expandBtn: document.getElementById('btn-lora-info-expand'),
    closeBtn: document.getElementById('btn-lora-info-close'),
    loading: document.getElementById('lora-info-loading'),
    error: document.getElementById('lora-info-error'),
    frameWrap: document.getElementById('lora-info-frame-wrap'),
    iframe: document.getElementById('lora-info-iframe'),
    txt: document.getElementById('lora-info-txt'),
  };
}

function positionInfoCard(anchorEl) {
  const { backdrop, card } = getInfoEls();
  if (!backdrop || !card || backdrop.classList.contains('is-hidden') || infoState.expanded) return;

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const margin = 16;
  const topMin = 74;

  const rect = anchorEl ? anchorEl.getBoundingClientRect() : null;
  const cardRect = card.getBoundingClientRect();
  const cardW = cardRect.width || Math.min(620, vw - margin * 2);
  const cardH = cardRect.height || Math.min(560, vh - 110);

  let left;
  let top;
  if (rect) {
    if (rect.right + 12 + cardW <= vw - margin) {
      left = rect.right + 12;
    } else if (rect.left - 12 - cardW >= margin) {
      left = rect.left - 12 - cardW;
    } else {
      left = rect.left + (rect.width - cardW) / 2;
    }
    top = rect.top;
  } else {
    left = (vw - cardW) / 2;
    top = (vh - cardH) / 2;
  }

  left = Math.max(margin, Math.min(vw - cardW - margin, left));
  top = Math.max(topMin, Math.min(vh - cardH - margin, top));

  card.style.left = `${Math.round(left)}px`;
  card.style.top = `${Math.round(top)}px`;
}

async function copyTextWithFallback(text) {
  if (!text) return false;
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback below
    }
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  ta.remove();
  return ok;
}

async function loadInfoFile(file) {
  const els = getInfoEls();
  if (!els.card || !file) return;

  infoState.activeFile = file;
  infoState.currentTxt = '';
  const token = ++infoState.loadToken;

  els.tabs.querySelectorAll('.lora-info-type-pill').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.infoType === file.type);
  });

  els.card.classList.toggle('is-txt-mode', file.type === 'txt');
  els.loading.classList.remove('is-hidden');
  els.error.classList.add('is-hidden');
  els.frameWrap.classList.add('is-hidden');
  els.txt.classList.add('is-hidden');
  els.copyBtn.classList.add('is-hidden');
  els.openTabBtn.classList.add('is-hidden');
  els.iframe.src = 'about:blank';

  requestAnimationFrame(() => positionInfoCard(infoState.activeCardEl));

  if (file.type === 'txt') {
    try {
      const text = await fetchLoraInfoText(file.url);
      if (token !== infoState.loadToken) return;
      infoState.currentTxt = text;
      els.txt.textContent = text.length > 0 ? text : '（文件内容为空）';
      els.loading.classList.add('is-hidden');
      els.txt.classList.remove('is-hidden');
      els.copyBtn.classList.remove('is-hidden');
      requestAnimationFrame(() => positionInfoCard(infoState.activeCardEl));
    } catch (err) {
      if (token !== infoState.loadToken) return;
      els.loading.classList.add('is-hidden');
      els.error.textContent = err.message || '加载资料失败';
      els.error.classList.remove('is-hidden');
    }
    return;
  }

  els.openTabBtn.href = file.url;
  els.openTabBtn.classList.remove('is-hidden');
  els.iframe.setAttribute(
    'sandbox',
    file.type === 'mhtml'
      ? 'allow-popups allow-popups-to-escape-sandbox'
      : 'allow-scripts allow-popups allow-popups-to-escape-sandbox'
  );
  els.iframe.onload = () => {
    if (token !== infoState.loadToken) return;
    els.loading.classList.add('is-hidden');
    els.frameWrap.classList.remove('is-hidden');
  };
  els.iframe.onerror = () => {
    if (token !== infoState.loadToken) return;
    els.loading.classList.add('is-hidden');
    els.error.textContent = '无法渲染该资料文件';
    els.error.classList.remove('is-hidden');
  };
  els.iframe.src = file.url;
}

export function closeLoraInfoCard() {
  const els = getInfoEls();
  if (!els.backdrop || els.backdrop.classList.contains('is-hidden')) return;
  infoState.loadToken += 1;
  els.backdrop.classList.add('is-hidden');
  els.iframe.onload = null;
  els.iframe.onerror = null;
  els.iframe.src = 'about:blank';
  els.card.classList.remove('is-expanded', 'is-txt-mode');
  if (infoState.activeCardEl) {
    infoState.activeCardEl.classList.remove('is-info-open');
  }
  infoState.activeLora = null;
  infoState.activeFile = null;
  infoState.activeCardEl = null;
  infoState.expanded = false;
  infoState.currentTxt = '';
}

export function openLoraInfoCard(lora, anchorEl) {
  const els = getInfoEls();
  if (!els.backdrop || !lora || !lora.has_info) return;

  if (infoState.activeCardEl && infoState.activeCardEl !== anchorEl) {
    infoState.activeCardEl.classList.remove('is-info-open');
  }

  infoState.activeLora = lora;
  infoState.activeCardEl = anchorEl || null;
  infoState.expanded = false;
  els.card.classList.remove('is-expanded');

  if (anchorEl) {
    anchorEl.classList.add('is-info-open');
  }

  els.title.textContent = lora.name || 'LoRA 资料';
  els.title.title = lora.id || lora.name || '';

  const files = Array.isArray(lora.info_files) && lora.info_files.length > 0
    ? lora.info_files
    : [{ type: lora.info_type || 'txt', url: lora.info_url }];

  els.tabs.innerHTML = '';
  for (const f of files) {
    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = 'lora-info-type-pill';
    pill.dataset.infoType = f.type;
    pill.textContent = (f.type || '').toUpperCase();
    pill.addEventListener('click', () => loadInfoFile(f));
    els.tabs.appendChild(pill);
  }

  els.backdrop.classList.remove('is-hidden');
  loadInfoFile(files[0]);
}

export function initLoraInfoCard({ onToast } = {}) {
  if (infoState.initialized) return;
  infoState.initialized = true;
  infoState.onToast = onToast || null;

  const els = getInfoEls();
  if (!els.backdrop) return;

  els.backdrop.addEventListener('click', (ev) => {
    if (ev.target === els.backdrop) {
      closeLoraInfoCard();
    }
  });
  els.closeBtn.addEventListener('click', closeLoraInfoCard);
  els.expandBtn.addEventListener('click', () => {
    infoState.expanded = !infoState.expanded;
    els.card.classList.toggle('is-expanded', infoState.expanded);
    if (!infoState.expanded) {
      requestAnimationFrame(() => positionInfoCard(infoState.activeCardEl));
    }
  });
  els.copyBtn.addEventListener('click', async () => {
    if (!infoState.currentTxt) return;
    const ok = await copyTextWithFallback(infoState.currentTxt);
    if (ok) {
      infoState.onToast?.('已复制资料内容');
    }
  });
  window.addEventListener('resize', () => {
    positionInfoCard(infoState.activeCardEl);
  });
}

function initialsOf(name) {
  const clean = (name || 'LoRA').replace(/[^A-Za-z0-9\u4e00-\u9fa5]/g, '');
  return clean.slice(0, 2).toUpperCase() || 'LR';
}

function formatMiB(bytes) {
  if (!bytes) return '';
  return `${(bytes / (1024 * 1024)).toFixed(0)} MiB`;
}

export function renderActiveLoras(onChange) {
  const container = document.getElementById('active-loras-list');
  const navBadge = document.getElementById('nav-lora-count');

  if (state.params.loras.length > 0) {
    navBadge.textContent = String(state.params.loras.length);
    navBadge.classList.remove('is-hidden');
  } else {
    navBadge.classList.add('is-hidden');
  }

  container.innerHTML = '';
  if (state.params.loras.length === 0) {
    const p = document.createElement('p');
    p.className = 'hint-line';
    p.textContent = '未启用';
    container.appendChild(p);
    return;
  }

  for (const item of state.params.loras) {
    const row = document.createElement('div');
    row.className = 'active-lora-row';

    const top = document.createElement('div');
    top.className = 'active-lora-top';

    const title = document.createElement('span');
    title.className = 'active-lora-name';
    title.textContent = item.name;
    title.title = item.id;

    const valWrap = document.createElement('div');
    valWrap.style.display = 'flex';
    valWrap.style.alignItems = 'center';
    valWrap.style.gap = '6px';

    const valLabel = document.createElement('span');
    valLabel.className = 'tabular-nums';
    valLabel.style.fontSize = '12px';
    valLabel.style.color = 'var(--label-secondary)';
    valLabel.textContent = item.strength.toFixed(2);

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'text-action-btn';
    removeBtn.style.color = 'var(--danger)';
    removeBtn.textContent = '移除';
    removeBtn.addEventListener('click', () => {
      state.params.loras = state.params.loras.filter((x) => x.id !== item.id);
      onChange?.();
    });

    valWrap.append(valLabel, removeBtn);
    top.append(title, valWrap);

    const slider = document.createElement('input');
    slider.type = 'range';
    slider.className = 'ios-slider';
    slider.min = '-2.0';
    slider.max = '2.0';
    slider.step = '0.05';
    slider.value = String(item.strength);
    slider.addEventListener('input', () => {
      item.strength = parseFloat(slider.value);
      valLabel.textContent = item.strength.toFixed(2);
      const gridSlider = document.querySelector(`.lora-grid-strength[data-lora-id="${CSS.escape(item.id)}"]`);
      if (gridSlider) gridSlider.value = slider.value;
    });

    row.append(top, slider);
    container.appendChild(row);
  }
}

export function renderLoraLibrary(onChange) {
  const folderRow = document.getElementById('lora-folder-pills');
  const grid = document.getElementById('lora-grid');
  const empty = document.getElementById('lora-empty');
  const summary = document.getElementById('lora-summary');

  const allLoras = state.models.loras || [];
  summary.textContent = `${allLoras.length} 个 · 已选 ${state.params.loras.length}`;

  // Folder filter pills
  const folders = new Set(['__all__']);
  for (const l of allLoras) {
    if (l.folder) folders.add(l.folder);
  }
  folderRow.innerHTML = '';
  if (folders.size > 1) {
    for (const f of folders) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `folder-chip${state.loraFilter.folder === f ? ' is-active' : ''}`;
      btn.textContent = f === '__all__' ? '全部目录' : f;
      btn.addEventListener('click', () => {
        state.loraFilter.folder = f;
        renderLoraLibrary(onChange);
      });
      folderRow.appendChild(btn);
    }
  }

  const q = state.loraFilter.query.trim().toLowerCase();
  const filtered = allLoras.filter((l) => {
    if (state.loraFilter.folder !== '__all__' && l.folder !== state.loraFilter.folder) return false;
    if (q && !l.name.toLowerCase().includes(q) && !l.id.toLowerCase().includes(q)) return false;
    return true;
  });

  grid.innerHTML = '';
  if (filtered.length === 0) {
    empty.classList.remove('is-hidden');
    return;
  }
  empty.classList.add('is-hidden');

  const selectedMap = new Map(state.params.loras.map((x) => [x.id, x]));

  for (const l of filtered) {
    const selected = selectedMap.get(l.id);
    const card = document.createElement('article');
    card.className = `content-card${selected ? ' is-selected' : ''}`;

    const thumb = document.createElement('div');
    thumb.className = 'card-thumb-box';
    if (l.has_preview && l.preview_url) {
      const img = document.createElement('img');
      img.loading = 'lazy';
      img.alt = l.name;
      img.src = l.preview_url;
      img.addEventListener('error', () => {
        const mono = document.createElement('div');
        mono.className = 'card-monogram';
        mono.innerHTML = `<span>${initialsOf(l.name)}</span><small>无预览图</small>`;
        img.replaceWith(mono);
      });
      thumb.appendChild(img);
    } else {
      const mono = document.createElement('div');
      mono.className = 'card-monogram';
      mono.innerHTML = `<span>${initialsOf(l.name)}</span><small>无预览图</small>`;
      thumb.appendChild(mono);
    }

    if (l.has_info) {
      const infoBtn = document.createElement('button');
      infoBtn.type = 'button';
      infoBtn.className = 'lora-info-btn';
      const typeLabel = (l.info_type || '').toUpperCase();
      infoBtn.title = typeLabel ? `查看资料 (${typeLabel})` : '查看资料';
      infoBtn.setAttribute('aria-label', infoBtn.title);
      infoBtn.innerHTML = `
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="9"/>
          <line x1="12" y1="16" x2="12" y2="11.5"/>
          <circle cx="12" cy="8" r="0.7" fill="currentColor"/>
        </svg>
      `;
      infoBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        ev.preventDefault();
        openLoraInfoCard(l, card);
      });
      thumb.appendChild(infoBtn);
    }

    if (selected) {
      const badge = document.createElement('span');
      badge.className = 'card-badge-corner tabular-nums';
      badge.textContent = `已启用 ${selected.strength.toFixed(2)}`;
      thumb.appendChild(badge);
    }

    const body = document.createElement('div');
    body.className = 'card-body';

    const title = document.createElement('h3');
    title.className = 'card-title';
    title.textContent = l.name;
    title.title = l.id;

    const sub = document.createElement('p');
    sub.className = 'card-sub tabular-nums';
    sub.textContent = `${l.folder ? l.folder + ' · ' : ''}${formatMiB(l.size_bytes)}`;

    body.append(title, sub);

    if (selected) {
      const ctrl = document.createElement('div');
      ctrl.className = 'lora-card-controls';
      ctrl.addEventListener('click', (ev) => ev.stopPropagation());

      const sl = document.createElement('input');
      sl.type = 'range';
      sl.className = 'ios-slider lora-grid-strength';
      sl.dataset.loraId = l.id;
      sl.min = '-2.0';
      sl.max = '2.0';
      sl.step = '0.05';
      sl.value = String(selected.strength);
      sl.addEventListener('input', () => {
        selected.strength = parseFloat(sl.value);
        const corner = thumb.querySelector('.card-badge-corner');
        if (corner) corner.textContent = `已启用 ${selected.strength.toFixed(2)}`;
        renderActiveLoras(onChange);
      });
      ctrl.appendChild(sl);
      body.appendChild(ctrl);
    }

    card.append(thumb, body);
    card.addEventListener('click', () => {
      if (selected) {
        state.params.loras = state.params.loras.filter((x) => x.id !== l.id);
      } else {
        state.params.loras.push({
          id: l.id,
          name: l.name,
          strength: 1.0,
          preview_url: l.preview_url || '',
        });
      }
      onChange?.();
    });

    grid.appendChild(card);
  }
}
