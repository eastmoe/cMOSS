import { deleteDesign, fetchDesigns, saveDesign } from './api.js';
import {
  EXAMPLE_LAYOUT_DESIGN,
  PRESET_CANVAS_SIZES,
  alignCanvas16,
  buildDraftJson,
  centeredBox,
  clampBoxToCanvas,
  compileLayoutDraft,
  createBlankDesign,
  generateDesignId,
  generateItemId,
  inspectImportJson,
  normalizeDesign,
  parseImportedLayoutJson,
  validateDesignForCompile,
} from './layout_compiler.js';
import { analyzeChinesePromptRisk, state } from './state.js';

function updateDesignCjkWarning(bannerId, text) {
  const banner = document.getElementById(bannerId);
  if (!banner) return;
  banner.classList.toggle('is-hidden', !analyzeChinesePromptRisk(text).risky);
}

const LOCAL_STORAGE_KEY = 'cmoss_designs_v1';
const MAX_HISTORY = 50;

const LABEL_META = {
  object: { name: '物体', short: 'OBJ', color: '#007AFF' },
  character: { name: '角色', short: 'CHR', color: '#AF52DE' },
  text: { name: '文字', short: 'TXT', color: '#34C759' },
};

let cb = {
  showToast: () => {},
  syncInspectorToggleUI: () => {},
  onImportToStudio: () => {},
};

let designs = [];
let activeDesign = null; // null => library view, object => editor view
let selectedItemId = null;
let editingRegionId = null;
let dirty = false;
let searchQuery = '';
let snap16 = true;
let showGrid = true;
let zoom = 1.0;
let fitScale = 1.0;
let panX = 0;
let panY = 0;
let spacePressed = false;

let undoStack = [];
let redoStack = [];
let activeGesture = null;
let exportTargetDesign = null;
let exportMode = 'compiled';
let importPreviewInfo = null;
let pendingDeleteCardId = null;
let pendingDeleteTimer = null;

const boxDomMap = new Map();

function cloneData(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function readLocalDesigns() {
  try {
    const raw = window.localStorage.getItem(LOCAL_STORAGE_KEY);
    if (!raw) return [];
    const arr = JSON.parse(raw);
    return Array.isArray(arr) ? arr.map(normalizeDesign) : [];
  } catch {
    return [];
  }
}

function writeLocalDesigns(list) {
  try {
    window.localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(list));
  } catch {
    // Ignore storage quota / privacy errors
  }
}

async function loadAllDesigns() {
  try {
    const data = await fetchDesigns();
    const serverList = Array.isArray(data?.designs) ? data.designs.map(normalizeDesign) : [];
    const localList = readLocalDesigns();
    // Merge any local-only designs if server list is empty and local has items
    if (serverList.length === 0 && localList.length > 0) {
      designs = localList;
    } else {
      designs = serverList;
      writeLocalDesigns(designs);
    }
  } catch {
    designs = readLocalDesigns();
  }
}

async function persistDesignToStore(design) {
  const normalized = normalizeDesign({
    ...design,
    updated_at: new Date().toISOString(),
  });
  const idx = designs.findIndex((d) => d.id === normalized.id);
  if (idx >= 0) {
    designs[idx] = normalized;
  } else {
    designs.unshift(normalized);
  }
  designs.sort((a, b) => (b.updated_at || '').localeCompare(a.updated_at || ''));
  writeLocalDesigns(designs);

  try {
    await saveDesign(normalized);
  } catch (err) {
    if (err?.status !== 404) {
      cb.showToast?.(`服务端保存失败，已暂存本地：${err.message}`);
    }
  }
  return normalized;
}

async function deleteDesignFromStore(id) {
  designs = designs.filter((d) => d.id !== id);
  writeLocalDesigns(designs);
  try {
    await deleteDesign(id);
  } catch (err) {
    if (err?.status !== 404 && err?.status !== 405) {
      cb.showToast?.(`删除时服务端返回异常：${err.message}`);
    }
  }
}

function setDirty(flag) {
  dirty = flag;
  const el = document.getElementById('design-save-status');
  if (!el) return;
  el.textContent = flag ? '未保存更改' : '已保存';
  el.classList.toggle('is-dirty', flag);
}

function pushUndoSnapshot() {
  if (!activeDesign) return;
  undoStack.push({
    design: cloneData(activeDesign),
    selectedItemId,
  });
  if (undoStack.length > MAX_HISTORY) {
    undoStack.shift();
  }
  redoStack = [];
  updateUndoRedoButtons();
}

function updateUndoRedoButtons() {
  const u = document.getElementById('btn-design-undo');
  const r = document.getElementById('btn-design-redo');
  if (u) u.disabled = undoStack.length === 0;
  if (r) r.disabled = redoStack.length === 0;
}

function performUndo() {
  if (!activeDesign || undoStack.length === 0) return;
  redoStack.push({
    design: cloneData(activeDesign),
    selectedItemId,
  });
  const snap = undoStack.pop();
  activeDesign = normalizeDesign(snap.design);
  selectedItemId = snap.selectedItemId;
  setDirty(true);
  updateUndoRedoButtons();
  renderEditorAll();
}

function performRedo() {
  if (!activeDesign || redoStack.length === 0) return;
  undoStack.push({
    design: cloneData(activeDesign),
    selectedItemId,
  });
  const snap = redoStack.pop();
  activeDesign = normalizeDesign(snap.design);
  selectedItemId = snap.selectedItemId;
  setDirty(true);
  updateUndoRedoButtons();
  renderEditorAll();
}

function isCssColorLike(str) {
  const s = (str || '').trim();
  if (!s) return false;
  if (/^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.test(s)) return true;
  if (/^(rgb|hsl)a?\(/i.test(s)) return true;
  if (typeof CSS !== 'undefined' && typeof CSS.supports === 'function') {
    return CSS.supports('color', s);
  }
  return false;
}

function isItemIncomplete(item) {
  if (!item.caption || !item.caption.trim()) return true;
  if (item.label === 'text' && (!item.text || !item.text.trim())) return true;
  return false;
}

/* =========================================================================
   Library Sub-View Rendering
   ========================================================================= */

function createMiniPreviewSvg(design) {
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${design.width} ${design.height}`);
  svg.setAttribute('class', 'design-thumb-svg');
  svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');

  const bg = document.createElementNS(svgNS, 'rect');
  bg.setAttribute('x', '0');
  bg.setAttribute('y', '0');
  bg.setAttribute('width', String(design.width));
  bg.setAttribute('height', String(design.height));
  bg.setAttribute('rx', String(Math.round(Math.min(design.width, design.height) * 0.025)));
  bg.setAttribute('class', 'design-thumb-bg');
  svg.appendChild(bg);

  for (const item of design.items) {
    const [x1, y1, x2, y2] = item.bbox;
    const color = LABEL_META[item.label]?.color || '#007AFF';
    const rect = document.createElementNS(svgNS, 'rect');
    rect.setAttribute('x', String(x1));
    rect.setAttribute('y', String(y1));
    rect.setAttribute('width', String(Math.max(4, x2 - x1)));
    rect.setAttribute('height', String(Math.max(4, y2 - y1)));
    rect.setAttribute('rx', String(Math.round(Math.min(design.width, design.height) * 0.012)));
    rect.setAttribute('fill', color);
    rect.setAttribute('fill-opacity', '0.18');
    rect.setAttribute('stroke', color);
    rect.setAttribute('stroke-width', String(Math.max(3, Math.round(Math.max(design.width, design.height) * 0.0045))));
    svg.appendChild(rect);
  }
  return svg;
}

function renderDesignLibrary() {
  const grid = document.getElementById('design-grid');
  const empty = document.getElementById('design-empty');
  const summary = document.getElementById('design-summary');
  if (!grid || !empty || !summary) return;

  const q = searchQuery.trim().toLowerCase();
  const filtered = designs.filter((d) => {
    if (!q) return true;
    const hay = [
      d.name,
      d.summary.caption,
      ...(d.summary.meta || []),
      ...d.items.map((it) => `${it.caption} ${it.text}`),
    ].join(' ').toLowerCase();
    return hay.includes(q);
  });

  summary.textContent = `${designs.length} 个设计${q ? ` · 匹配 ${filtered.length} 个` : ''}`;
  grid.innerHTML = '';

  if (filtered.length === 0) {
    empty.classList.remove('is-hidden');
    return;
  }
  empty.classList.add('is-hidden');

  for (const d of filtered) {
    const card = document.createElement('article');
    card.className = 'content-card design-card';

    const thumb = document.createElement('div');
    thumb.className = 'card-thumb-box design-card-thumb';
    thumb.appendChild(createMiniPreviewSvg(d));

    const resBadge = document.createElement('span');
    resBadge.className = 'card-badge-corner tabular-nums';
    resBadge.textContent = `${d.width}×${d.height}`;
    thumb.appendChild(resBadge);

    const quickActions = document.createElement('div');
    quickActions.className = 'design-card-quick-actions';

    const exportBtn = document.createElement('button');
    exportBtn.type = 'button';
    exportBtn.className = 'card-pill-btn';
    exportBtn.textContent = '导出';
    exportBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      openExportModal(d);
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'card-pill-btn is-danger';
    const isArmed = pendingDeleteCardId === d.id;
    delBtn.textContent = isArmed ? '确认删除' : '删除';
    delBtn.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      if (pendingDeleteCardId !== d.id) {
        pendingDeleteCardId = d.id;
        clearTimeout(pendingDeleteTimer);
        pendingDeleteTimer = setTimeout(() => {
          pendingDeleteCardId = null;
          renderDesignLibrary();
        }, 3000);
        renderDesignLibrary();
        return;
      }
      pendingDeleteCardId = null;
      clearTimeout(pendingDeleteTimer);
      await deleteDesignFromStore(d.id);
      cb.showToast?.('已删除设计');
      renderDesignLibrary();
    });

    quickActions.append(exportBtn, delBtn);
    thumb.appendChild(quickActions);

    const body = document.createElement('div');
    body.className = 'card-body';

    const title = document.createElement('h3');
    title.className = 'card-title';
    title.textContent = d.name;

    const sub = document.createElement('p');
    sub.className = 'card-sub';
    sub.textContent = d.summary.caption || '暂无全局提示词';

    const metaRow = document.createElement('div');
    metaRow.className = 'design-card-meta-row';

    const countSpan = document.createElement('span');
    countSpan.className = 'tabular-nums';
    countSpan.textContent = `${d.items.length} 个区域`;
    metaRow.appendChild(countSpan);

    if (d.summary.palette.length > 0) {
      const dots = document.createElement('div');
      dots.className = 'design-card-swatches';
      for (const color of d.summary.palette.slice(0, 5)) {
        const dot = document.createElement('span');
        dot.className = 'palette-swatch-dot';
        if (isCssColorLike(color)) {
          dot.style.background = color;
        }
        dot.title = color;
        dots.appendChild(dot);
      }
      metaRow.appendChild(dots);
    }

    body.append(title, sub, metaRow);
    card.append(thumb, body);
    card.addEventListener('click', () => enterEditor(d));
    grid.appendChild(card);
  }
}

/* =========================================================================
   Editor Sub-View Navigation & Layout
   ========================================================================= */

function syncSubViewVisibility() {
  const lib = document.getElementById('design-library-pane');
  const ed = document.getElementById('design-editor-pane');
  const inEditor = Boolean(activeDesign);
  if (lib) lib.classList.toggle('is-hidden', inEditor);
  if (ed) ed.classList.toggle('is-hidden', !inEditor);
  document.body.classList.toggle('design-in-editor', inEditor);
  document.body.classList.toggle('design-inspector-collapsed', !state.designInspectorOpen);
  cb.syncInspectorToggleUI?.();
}

function enterEditor(design) {
  activeDesign = normalizeDesign(cloneData(design));
  selectedItemId = activeDesign.items[activeDesign.items.length - 1]?.id || null;
  undoStack = [];
  redoStack = [];
  zoom = 1.0;
  panX = 0;
  panY = 0;
  boxDomMap.clear();
  const layer = document.getElementById('design-boxes-layer');
  if (layer) layer.innerHTML = '';

  setDirty(false);
  updateUndoRedoButtons();
  syncSubViewVisibility();
  renderEditorAll();
  requestAnimationFrame(fitArtboardToViewport);
}

function exitEditorToLibrary() {
  activeDesign = null;
  selectedItemId = null;
  undoStack = [];
  redoStack = [];
  boxDomMap.clear();
  const layer = document.getElementById('design-boxes-layer');
  if (layer) layer.innerHTML = '';
  syncSubViewVisibility();
  renderDesignLibrary();
}

function fitArtboardToViewport() {
  const viewport = document.getElementById('design-viewport');
  if (!viewport || !activeDesign) return;
  const padX = 72;
  const padY = 120;
  const availW = Math.max(200, viewport.clientWidth - padX);
  const availH = Math.max(200, viewport.clientHeight - padY);
  fitScale = Math.min(availW / activeDesign.width, availH / activeDesign.height, 1.0);
  fitScale = Math.max(0.1, fitScale);
  applyArtboardTransform();
}

function getTotalScale() {
  return Math.max(0.05, fitScale * zoom);
}

function applyArtboardTransform() {
  const board = document.getElementById('design-artboard');
  const zoomLbl = document.getElementById('design-zoom-label');
  if (!board || !activeDesign) return;
  const s = getTotalScale();
  board.style.width = `${activeDesign.width}px`;
  board.style.height = `${activeDesign.height}px`;
  board.style.transform = `translate3d(${panX}px, ${panY}px, 0) scale(${s})`;
  board.style.setProperty('--inv-scale', String(1 / s));
  if (zoomLbl) {
    zoomLbl.textContent = `${Math.round(zoom * 100)}%`;
  }
}

/* =========================================================================
   In-Place Box DOM Reconciliation (Preserves dblclick on overlapping boxes!)
   ========================================================================= */

function createBoxElement(item) {
  const el = document.createElement('div');
  el.className = 'design-bbox';
  el.dataset.itemId = item.id;

  const badge = document.createElement('div');
  badge.className = 'design-bbox-badge';
  const badgeIndex = document.createElement('span');
  badgeIndex.className = 'design-bbox-idx tabular-nums';
  const badgeType = document.createElement('span');
  badgeType.className = 'design-bbox-type';
  const warnDot = document.createElement('span');
  warnDot.className = 'design-bbox-warn is-hidden';
  warnDot.title = '缺少提示词描述或文字内容';
  warnDot.textContent = '!';
  badge.append(badgeIndex, badgeType, warnDot);

  const quickBar = document.createElement('div');
  quickBar.className = 'design-bbox-actions';
  const editBtn = document.createElement('button');
  editBtn.type = 'button';
  editBtn.className = 'bbox-mini-btn';
  editBtn.textContent = '编辑';
  editBtn.title = '编辑区域提示词 (双击框)';
  editBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
  editBtn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    openRegionEditor(item.id);
  });

  const delBtn = document.createElement('button');
  delBtn.type = 'button';
  delBtn.className = 'bbox-mini-btn is-danger';
  delBtn.textContent = '×';
  delBtn.title = '删除区域';
  delBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
  delBtn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    deleteRegionById(item.id);
  });
  quickBar.append(editBtn, delBtn);

  const content = document.createElement('div');
  content.className = 'design-bbox-content';
  const textEl = document.createElement('div');
  textEl.className = 'design-bbox-text';
  const capEl = document.createElement('div');
  capEl.className = 'design-bbox-caption';
  content.append(textEl, capEl);

  el.append(badge, quickBar, content);

  const dirs = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];
  for (const dir of dirs) {
    const handle = document.createElement('div');
    handle.className = `design-resize-handle handle-${dir}`;
    handle.dataset.dir = dir;
    handle.addEventListener('pointerdown', (ev) => startResizeGesture(ev, item.id, dir));
    el.appendChild(handle);
  }

  el.addEventListener('pointerdown', (ev) => startBoxPointerGesture(ev, item.id));
  el.addEventListener('dblclick', (ev) => {
    ev.stopPropagation();
    openRegionEditor(item.id);
  });

  return el;
}

function updateBoxElementVisuals(el, item, index, zIndex) {
  const [x1, y1, x2, y2] = item.bbox;
  const meta = LABEL_META[item.label] || LABEL_META.object;
  const isSelected = item.id === selectedItemId;
  const incomplete = isItemIncomplete(item);

  el.style.left = `${x1}px`;
  el.style.top = `${y1}px`;
  el.style.width = `${Math.max(4, x2 - x1)}px`;
  el.style.height = `${Math.max(4, y2 - y1)}px`;
  el.style.zIndex = String(zIndex);
  el.style.setProperty('--box-color', meta.color);

  el.dataset.label = item.label;
  el.classList.toggle('is-selected', isSelected);
  el.classList.toggle('is-incomplete', incomplete);

  el.querySelector('.design-bbox-idx').textContent = `#${index + 1}`;
  el.querySelector('.design-bbox-type').textContent = meta.name;
  el.querySelector('.design-bbox-warn').classList.toggle('is-hidden', !incomplete);

  const textEl = el.querySelector('.design-bbox-text');
  const capEl = el.querySelector('.design-bbox-caption');
  if (item.label === 'text' && item.text.trim()) {
    textEl.textContent = `“${item.text}”`;
    textEl.classList.remove('is-hidden');
  } else {
    textEl.textContent = '';
    textEl.classList.add('is-hidden');
  }

  if (item.caption.trim()) {
    capEl.textContent = item.caption;
    capEl.classList.remove('is-placeholder');
  } else {
    capEl.textContent = '双击编辑提示词';
    capEl.classList.add('is-placeholder');
  }
}

function renderArtboardBoxes() {
  const layer = document.getElementById('design-boxes-layer');
  if (!layer || !activeDesign) return;

  const liveIds = new Set(activeDesign.items.map((it) => it.id));
  for (const [id, el] of boxDomMap.entries()) {
    if (!liveIds.has(id)) {
      el.remove();
      boxDomMap.delete(id);
    }
  }

  activeDesign.items.forEach((item, index) => {
    let el = boxDomMap.get(item.id);
    if (!el) {
      el = createBoxElement(item);
      boxDomMap.set(item.id, el);
      layer.appendChild(el);
    }
    updateBoxElementVisuals(el, item, index, index + 2);
  });
}

function bringItemToFront(itemId, recordUndo = true) {
  if (!activeDesign) return;
  const idx = activeDesign.items.findIndex((it) => it.id === itemId);
  if (idx < 0) return;
  if (idx !== activeDesign.items.length - 1) {
    if (recordUndo) pushUndoSnapshot();
    const [item] = activeDesign.items.splice(idx, 1);
    activeDesign.items.push(item);
    setDirty(true);
  }
  selectedItemId = itemId;
  renderArtboardBoxes();
  renderRegionLayersList();
}

function deleteRegionById(itemId) {
  if (!activeDesign) return;
  const idx = activeDesign.items.findIndex((it) => it.id === itemId);
  if (idx < 0) return;
  pushUndoSnapshot();
  activeDesign.items.splice(idx, 1);
  if (selectedItemId === itemId) {
    selectedItemId = activeDesign.items[activeDesign.items.length - 1]?.id || null;
  }
  setDirty(true);
  renderArtboardBoxes();
  renderRegionLayersList();
}

function showHudPill(bbox, canvasX, canvasY) {
  const hud = document.getElementById('design-hud-pill');
  if (!hud) return;
  const [x1, y1, x2, y2] = bbox;
  hud.textContent = `${x1}, ${y1} · ${x2 - x1}×${y2 - y1}`;
  hud.style.left = `${Math.max(8, canvasX)}px`;
  hud.style.top = `${Math.max(8, canvasY)}px`;
  hud.classList.remove('is-hidden');
}

function hideHudPill() {
  const hud = document.getElementById('design-hud-pill');
  if (hud) hud.classList.add('is-hidden');
}

function maybeSnap(val, altKey) {
  const useSnap = altKey ? !snap16 : snap16;
  return useSnap ? Math.round(val / 16) * 16 : Math.round(val);
}

function clientToCanvasPoint(clientX, clientY) {
  const board = document.getElementById('design-artboard');
  const rect = board.getBoundingClientRect();
  const s = getTotalScale();
  return {
    x: (clientX - rect.left) / s,
    y: (clientY - rect.top) / s,
  };
}

/* =========================================================================
   Pointer Gestures: Draw, Drag, Resize, Pan
   ========================================================================= */

function startBoxPointerGesture(ev, itemId) {
  if (ev.button !== 0 || spacePressed || !activeDesign) return;
  ev.stopPropagation();

  // Bring clicked box to front in-place without destroying its DOM node so dblclick fires cleanly.
  const idx = activeDesign.items.findIndex((it) => it.id === itemId);
  if (idx < 0) return;
  const needsReorder = idx !== activeDesign.items.length - 1;
  const item = activeDesign.items[idx];
  const origBbox = [...item.bbox];

  if (needsReorder) {
    pushUndoSnapshot();
    activeDesign.items.splice(idx, 1);
    activeDesign.items.push(item);
    setDirty(true);
  }
  selectedItemId = itemId;
  renderArtboardBoxes();
  renderRegionLayersList();

  const el = boxDomMap.get(itemId);
  if (el && el.setPointerCapture) {
    try { el.setPointerCapture(ev.pointerId); } catch {}
  }

  activeGesture = {
    type: 'drag',
    pointerId: ev.pointerId,
    itemId,
    startClientX: ev.clientX,
    startClientY: ev.clientY,
    origBbox,
    moved: false,
    undoPushed: false,
  };
}

function startResizeGesture(ev, itemId, dir) {
  if (ev.button !== 0 || spacePressed || !activeDesign) return;
  ev.stopPropagation();
  const item = activeDesign.items.find((it) => it.id === itemId);
  if (!item) return;

  selectedItemId = itemId;
  renderArtboardBoxes();
  renderRegionLayersList();

  if (ev.currentTarget?.setPointerCapture) {
    try { ev.currentTarget.setPointerCapture(ev.pointerId); } catch {}
  }

  activeGesture = {
    type: 'resize',
    pointerId: ev.pointerId,
    itemId,
    dir,
    startClientX: ev.clientX,
    startClientY: ev.clientY,
    origBbox: [...item.bbox],
    moved: false,
    undoPushed: false,
  };
}

function startArtboardPointerGesture(ev) {
  if (!activeDesign) return;
  if (ev.button === 1 || (ev.button === 0 && spacePressed)) {
    ev.preventDefault();
    activeGesture = {
      type: 'pan',
      pointerId: ev.pointerId,
      startClientX: ev.clientX,
      startClientY: ev.clientY,
      origPanX: panX,
      origPanY: panY,
    };
    return;
  }

  if (ev.button !== 0) return;
  if (ev.target.closest('.design-bbox')) return;

  const pt = clientToCanvasPoint(ev.clientX, ev.clientY);
  const startX = Math.max(0, Math.min(activeDesign.width, maybeSnap(pt.x, ev.altKey)));
  const startY = Math.max(0, Math.min(activeDesign.height, maybeSnap(pt.y, ev.altKey)));

  selectedItemId = null;
  renderArtboardBoxes();
  renderRegionLayersList();

  if (ev.currentTarget?.setPointerCapture) {
    try { ev.currentTarget.setPointerCapture(ev.pointerId); } catch {}
  }

  activeGesture = {
    type: 'draw',
    pointerId: ev.pointerId,
    startX,
    startY,
    curX: startX,
    curY: startY,
    startClientX: ev.clientX,
    startClientY: ev.clientY,
  };
}

function handleGlobalPointerMove(ev) {
  if (!activeGesture || ev.pointerId !== activeGesture.pointerId || !activeDesign) return;

  if (activeGesture.type === 'pan') {
    panX = activeGesture.origPanX + (ev.clientX - activeGesture.startClientX);
    panY = activeGesture.origPanY + (ev.clientY - activeGesture.startClientY);
    applyArtboardTransform();
    return;
  }

  const s = getTotalScale();

  if (activeGesture.type === 'drag') {
    const dist = Math.hypot(ev.clientX - activeGesture.startClientX, ev.clientY - activeGesture.startClientY);
    if (!activeGesture.moved && dist <= 3) return;
    activeGesture.moved = true;
    if (!activeGesture.undoPushed) {
      pushUndoSnapshot();
      activeGesture.undoPushed = true;
    }

    const item = activeDesign.items.find((it) => it.id === activeGesture.itemId);
    if (!item) return;

    const [ox1, oy1, ox2, oy2] = activeGesture.origBbox;
    const bw = ox2 - ox1;
    const bh = oy2 - oy1;
    const dx = (ev.clientX - activeGesture.startClientX) / s;
    const dy = (ev.clientY - activeGesture.startClientY) / s;

    let nx1 = maybeSnap(ox1 + dx, ev.altKey);
    let ny1 = maybeSnap(oy1 + dy, ev.altKey);
    nx1 = Math.max(0, Math.min(activeDesign.width - bw, nx1));
    ny1 = Math.max(0, Math.min(activeDesign.height - bh, ny1));

    item.bbox = [nx1, ny1, nx1 + bw, ny1 + bh];
    setDirty(true);
    const el = boxDomMap.get(item.id);
    if (el) {
      const idx = activeDesign.items.indexOf(item);
      updateBoxElementVisuals(el, item, idx, idx + 2);
    }
    showHudPill(item.bbox, item.bbox[0], Math.max(4, item.bbox[1] - 28));
    return;
  }

  if (activeGesture.type === 'resize') {
    const dist = Math.hypot(ev.clientX - activeGesture.startClientX, ev.clientY - activeGesture.startClientY);
    if (!activeGesture.moved && dist <= 2) return;
    activeGesture.moved = true;
    if (!activeGesture.undoPushed) {
      pushUndoSnapshot();
      activeGesture.undoPushed = true;
    }

    const item = activeDesign.items.find((it) => it.id === activeGesture.itemId);
    if (!item) return;

    const minSize = 16;
    let [x1, y1, x2, y2] = activeGesture.origBbox;
    const dx = (ev.clientX - activeGesture.startClientX) / s;
    const dy = (ev.clientY - activeGesture.startClientY) / s;
    const dir = activeGesture.dir;

    if (dir.includes('w')) {
      x1 = Math.max(0, Math.min(x2 - minSize, maybeSnap(x1 + dx, ev.altKey)));
    }
    if (dir.includes('e')) {
      x2 = Math.min(activeDesign.width, Math.max(x1 + minSize, maybeSnap(x2 + dx, ev.altKey)));
    }
    if (dir.includes('n')) {
      y1 = Math.max(0, Math.min(y2 - minSize, maybeSnap(y1 + dy, ev.altKey)));
    }
    if (dir.includes('s')) {
      y2 = Math.min(activeDesign.height, Math.max(y1 + minSize, maybeSnap(y2 + dy, ev.altKey)));
    }

    item.bbox = [x1, y1, x2, y2];
    setDirty(true);
    const el = boxDomMap.get(item.id);
    if (el) {
      const idx = activeDesign.items.indexOf(item);
      updateBoxElementVisuals(el, item, idx, idx + 2);
    }
    showHudPill(item.bbox, item.bbox[0], Math.max(4, item.bbox[1] - 28));
    return;
  }

  if (activeGesture.type === 'draw') {
    const pt = clientToCanvasPoint(ev.clientX, ev.clientY);
    activeGesture.curX = Math.max(0, Math.min(activeDesign.width, maybeSnap(pt.x, ev.altKey)));
    activeGesture.curY = Math.max(0, Math.min(activeDesign.height, maybeSnap(pt.y, ev.altKey)));

    const x1 = Math.min(activeGesture.startX, activeGesture.curX);
    const y1 = Math.min(activeGesture.startY, activeGesture.curY);
    const x2 = Math.max(activeGesture.startX, activeGesture.curX);
    const y2 = Math.max(activeGesture.startY, activeGesture.curY);

    const preview = document.getElementById('design-draw-preview');
    if (preview) {
      preview.style.left = `${x1}px`;
      preview.style.top = `${y1}px`;
      preview.style.width = `${Math.max(1, x2 - x1)}px`;
      preview.style.height = `${Math.max(1, y2 - y1)}px`;
      preview.classList.remove('is-hidden');
    }
    showHudPill([x1, y1, x2, y2], x1, Math.max(4, y1 - 28));
  }
}

function handleGlobalPointerUp(ev) {
  if (!activeGesture || ev.pointerId !== activeGesture.pointerId) return;
  const g = activeGesture;
  activeGesture = null;
  hideHudPill();

  const preview = document.getElementById('design-draw-preview');
  if (preview) preview.classList.add('is-hidden');

  if (g.type === 'draw' && activeDesign) {
    const x1 = Math.min(g.startX, g.curX);
    const y1 = Math.min(g.startY, g.curY);
    const x2 = Math.max(g.startX, g.curX);
    const y2 = Math.max(g.startY, g.curY);
    const screenDist = Math.hypot(ev.clientX - g.startClientX, ev.clientY - g.startClientY);

    if ((x2 - x1) >= 12 && (y2 - y1) >= 12 && screenDist >= 6) {
      pushUndoSnapshot();
      const newItem = {
        id: generateItemId(),
        label: 'object',
        caption: '',
        text: '',
        tags: [],
        palette: [],
        bbox: [x1, y1, x2, y2],
      };
      activeDesign.items.push(newItem);
      selectedItemId = newItem.id;
      setDirty(true);
      renderArtboardBoxes();
      renderRegionLayersList();
    }
  } else if ((g.type === 'drag' || g.type === 'resize') && g.moved) {
    renderRegionLayersList();
  }
}

/* =========================================================================
   Right Inspector & Chip Editors
   ========================================================================= */

function renderChipList(containerId, values, { isColor = false, onRemove }) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = '';
  for (let i = 0; i < values.length; i++) {
    const val = values[i];
    const chip = document.createElement('span');
    chip.className = 'design-chip';

    if (isColor && isCssColorLike(val)) {
      const dot = document.createElement('span');
      dot.className = 'palette-swatch-dot';
      dot.style.background = val;
      chip.appendChild(dot);
    }

    const txt = document.createElement('span');
    txt.textContent = val;
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'design-chip-remove';
    rm.setAttribute('aria-label', `移除 ${val}`);
    rm.textContent = '×';
    rm.addEventListener('click', () => onRemove(i));

    chip.append(txt, rm);
    container.appendChild(chip);
  }
}

function renderInspectorFields() {
  if (!activeDesign) return;
  document.getElementById('design-edit-name').value = activeDesign.name;
  document.getElementById('design-edit-w').value = String(activeDesign.width);
  document.getElementById('design-edit-h').value = String(activeDesign.height);
  document.getElementById('design-res-badge').textContent = `${activeDesign.width} × ${activeDesign.height}`;
  document.getElementById('design-summary-caption').value = activeDesign.summary.caption;
  updateDesignCjkWarning('design-summary-cjk-warning', activeDesign.summary.caption);

  document.querySelectorAll('#design-canvas-type-group .design-seg-btn').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.canvas === activeDesign.summary.canvas);
  });

  renderChipList('design-meta-chips', activeDesign.summary.meta, {
    isColor: false,
    onRemove: (idx) => {
      pushUndoSnapshot();
      activeDesign.summary.meta.splice(idx, 1);
      setDirty(true);
      renderInspectorFields();
    },
  });

  renderChipList('design-palette-chips', activeDesign.summary.palette, {
    isColor: true,
    onRemove: (idx) => {
      pushUndoSnapshot();
      activeDesign.summary.palette.splice(idx, 1);
      setDirty(true);
      renderInspectorFields();
    },
  });
}

function renderRegionLayersList() {
  const list = document.getElementById('design-items-list');
  const count = document.getElementById('design-items-count');
  if (!list || !count || !activeDesign) return;

  count.textContent = String(activeDesign.items.length);
  list.innerHTML = '';

  if (activeDesign.items.length === 0) {
    const p = document.createElement('p');
    p.className = 'hint-line';
    p.textContent = '在左侧画布空白处按住左键拖动画框，或点击“+ 添加区域”。';
    list.appendChild(p);
    return;
  }

  // Show top-most layer first in list (index descending) for intuitive layer stack order
  for (let i = activeDesign.items.length - 1; i >= 0; i--) {
    const item = activeDesign.items[i];
    const meta = LABEL_META[item.label] || LABEL_META.object;
    const incomplete = isItemIncomplete(item);

    const row = document.createElement('div');
    row.className = `design-layer-row${item.id === selectedItemId ? ' is-selected' : ''}`;

    const dot = document.createElement('span');
    dot.className = 'design-layer-dot';
    dot.style.background = meta.color;

    const info = document.createElement('div');
    info.className = 'design-layer-info';

    const topLine = document.createElement('div');
    topLine.className = 'design-layer-top';
    const title = document.createElement('span');
    title.className = 'design-layer-title';
    title.textContent = `#${i + 1} ${meta.name}${item.label === 'text' && item.text ? ` · ${item.text}` : ''}`;
    topLine.appendChild(title);

    if (incomplete) {
      const warn = document.createElement('span');
      warn.className = 'design-layer-warn';
      warn.textContent = '待完善';
      topLine.appendChild(warn);
    }

    const sub = document.createElement('div');
    sub.className = 'design-layer-sub tabular-nums';
    const [x1, y1, x2, y2] = item.bbox;
    sub.textContent = item.caption.trim()
      ? `${x2 - x1}×${y2 - y1} · ${item.caption}`
      : `${x2 - x1}×${y2 - y1} · 双击编辑提示词`;

    info.append(topLine, sub);

    const actions = document.createElement('div');
    actions.className = 'design-layer-actions';

    const editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.className = 'text-action-btn';
    editBtn.textContent = '编辑';
    editBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      openRegionEditor(item.id);
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'text-action-btn';
    delBtn.style.color = 'var(--danger)';
    delBtn.textContent = '删除';
    delBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      deleteRegionById(item.id);
    });

    actions.append(editBtn, delBtn);
    row.append(dot, info, actions);

    row.addEventListener('click', () => bringItemToFront(item.id, true));
    row.addEventListener('dblclick', () => openRegionEditor(item.id));
    list.appendChild(row);
  }
}

function renderEditorAll() {
  if (!activeDesign) return;
  applyArtboardTransform();
  renderArtboardBoxes();
  renderInspectorFields();
  renderRegionLayersList();
}

/* =========================================================================
   Modals: Create, Import, Export, Region Editor
   ========================================================================= */

function openCreateModal() {
  const backdrop = document.getElementById('design-create-backdrop');
  const presetsWrap = document.getElementById('design-create-presets');
  const nameInput = document.getElementById('design-create-name');
  const wInput = document.getElementById('design-create-w');
  const hInput = document.getElementById('design-create-h');

  presetsWrap.innerHTML = '';
  for (const p of PRESET_CANVAS_SIZES) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'ratio-chip';
    chip.textContent = p.label;
    chip.dataset.w = String(p.width);
    chip.dataset.h = String(p.height);
    chip.addEventListener('click', () => {
      wInput.value = String(p.width);
      hInput.value = String(p.height);
      syncCreatePresetChips();
    });
    presetsWrap.appendChild(chip);
  }

  nameInput.value = `新设计 ${designs.length + 1}`;
  wInput.value = '1024';
  hInput.value = '1024';
  syncCreatePresetChips();

  backdrop.classList.remove('is-hidden');
  backdrop.style.display = 'flex';
  nameInput.focus();
  nameInput.select();
}

function syncCreatePresetChips() {
  const w = Number(document.getElementById('design-create-w').value);
  const h = Number(document.getElementById('design-create-h').value);
  document.querySelectorAll('#design-create-presets .ratio-chip').forEach((chip) => {
    chip.classList.toggle('is-active', Number(chip.dataset.w) === w && Number(chip.dataset.h) === h);
  });
}

function closeCreateModal() {
  const b = document.getElementById('design-create-backdrop');
  b.classList.add('is-hidden');
  b.style.display = 'none';
}

function openImportModal() {
  const backdrop = document.getElementById('design-import-backdrop');
  document.getElementById('design-import-name').value = `导入设计 ${designs.length + 1}`;
  document.getElementById('design-import-json').value = '';
  document.getElementById('design-import-file').value = '';
  updateImportPreview();
  backdrop.classList.remove('is-hidden');
  backdrop.style.display = 'flex';
  document.getElementById('design-import-json').focus();
}

function closeImportModal() {
  const b = document.getElementById('design-import-backdrop');
  b.classList.add('is-hidden');
  b.style.display = 'none';
}

function updateImportPreview() {
  const raw = document.getElementById('design-import-json').value;
  const statusEl = document.getElementById('design-import-status');
  const dimsWrap = document.getElementById('design-import-dims-wrap');
  const confirmBtn = document.getElementById('btn-design-import-confirm');

  if (!raw.trim()) {
    importPreviewInfo = null;
    statusEl.classList.add('is-hidden');
    dimsWrap.classList.add('is-hidden');
    confirmBtn.disabled = true;
    return;
  }

  const info = inspectImportJson(raw);
  importPreviewInfo = info;
  statusEl.classList.remove('is-hidden', 'is-error', 'is-ok');

  if (!info.valid) {
    statusEl.classList.add('is-error');
    statusEl.textContent = info.error;
    dimsWrap.classList.add('is-hidden');
    confirmBtn.disabled = true;
    return;
  }

  statusEl.classList.add('is-ok');
  if (info.kind === 'draft') {
    statusEl.textContent = `已识别为草稿 JSON (abs/xyxy) · 画布 ${info.width}×${info.height} · ${info.itemCount} 个区域`;
    dimsWrap.classList.add('is-hidden');
  } else {
    statusEl.textContent = `已识别为 MOSS-Image 提示词 JSON (abs_centralized/yxyx) · ${info.itemCount} 个区域 · 建议画布至少 ${info.minWidth}×${info.minHeight}`;
    document.getElementById('design-import-w').value = String(info.suggestedWidth);
    document.getElementById('design-import-h').value = String(info.suggestedHeight);
    dimsWrap.classList.remove('is-hidden');
  }
  confirmBtn.disabled = false;
}

function openExportModal(design) {
  exportTargetDesign = normalizeDesign(design);
  exportMode = 'compiled';
  const backdrop = document.getElementById('design-export-backdrop');
  document.getElementById('design-export-res-badge').textContent = `${exportTargetDesign.width} × ${exportTargetDesign.height}`;
  renderExportContent();
  backdrop.classList.remove('is-hidden');
  backdrop.style.display = 'flex';
}

function closeExportModal() {
  const b = document.getElementById('design-export-backdrop');
  b.classList.add('is-hidden');
  b.style.display = 'none';
  exportTargetDesign = null;
}

function renderExportContent() {
  if (!exportTargetDesign) return;
  document.querySelectorAll('#design-export-mode-group .design-seg-btn').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.exportMode === exportMode);
  });

  const statusEl = document.getElementById('design-export-status');
  const ta = document.getElementById('design-export-textarea');
  statusEl.classList.remove('is-hidden', 'is-error', 'is-ok');

  if (exportMode === 'draft') {
    const draft = buildDraftJson(exportTargetDesign);
    statusEl.classList.add('is-ok');
    statusEl.textContent = `可编辑草稿 JSON（含画布 ${exportTargetDesign.width}×${exportTargetDesign.height} 与 abs/xyxy 坐标）`;
    ta.value = JSON.stringify(draft, null, 2);
    return;
  }

  const res = validateDesignForCompile(exportTargetDesign);
  if (!res.ok) {
    statusEl.classList.add('is-error');
    statusEl.textContent = `暂无法编译为正式提示词：${res.errors[0].message}`;
    ta.value = '';
  } else {
    statusEl.classList.add('is-ok');
    statusEl.textContent = `已编译为单行 MOSS-Image 提示词 JSON（生图时请同步设置画幅为 ${exportTargetDesign.width}×${exportTargetDesign.height}）`;
    ta.value = res.compiled;
  }
}

/* =========================================================================
   Region Editor Modal
   ========================================================================= */

let regionDraftTags = [];
let regionDraftPalette = [];
let regionDraftLabel = 'object';

function openRegionEditor(itemId) {
  if (!activeDesign) return;
  const item = activeDesign.items.find((it) => it.id === itemId);
  if (!item) return;

  editingRegionId = itemId;
  selectedItemId = itemId;
  regionDraftLabel = item.label;
  regionDraftTags = [...item.tags];
  regionDraftPalette = [...item.palette];

  const backdrop = document.getElementById('region-editor-backdrop');
  document.getElementById('region-text-input').value = item.text || '';
  document.getElementById('region-caption-input').value = item.caption || '';
  updateDesignCjkWarning('region-caption-cjk-warning', item.caption || '');
  document.getElementById('region-tags-input').value = '';
  document.getElementById('region-palette-input').value = '';

  const [x1, y1, x2, y2] = item.bbox;
  document.getElementById('region-box-x').value = String(x1);
  document.getElementById('region-box-y').value = String(y1);
  document.getElementById('region-box-w').value = String(x2 - x1);
  document.getElementById('region-box-h').value = String(y2 - y1);

  syncRegionLabelUI();
  renderRegionChips();
  updateRegionCenteredBadge();

  backdrop.classList.remove('is-hidden');
  backdrop.style.display = 'flex';
  if (regionDraftLabel === 'text') {
    document.getElementById('region-text-input').focus();
  } else {
    document.getElementById('region-caption-input').focus();
  }
}

function closeRegionEditor(commit = true) {
  const backdrop = document.getElementById('region-editor-backdrop');
  if (backdrop.classList.contains('is-hidden')) return;

  if (commit && activeDesign && editingRegionId) {
    const item = activeDesign.items.find((it) => it.id === editingRegionId);
    if (item) {
      pushUndoSnapshot();
      item.label = regionDraftLabel;
      item.text = document.getElementById('region-text-input').value;
      item.caption = document.getElementById('region-caption-input').value;
      item.tags = [...regionDraftTags];
      item.palette = [...regionDraftPalette];

      const x = Number(document.getElementById('region-box-x').value) || 0;
      const y = Number(document.getElementById('region-box-y').value) || 0;
      const w = Math.max(4, Number(document.getElementById('region-box-w').value) || 16);
      const h = Math.max(4, Number(document.getElementById('region-box-h').value) || 16);
      item.bbox = clampBoxToCanvas([x, y, x + w, y + h], activeDesign.width, activeDesign.height, 4);

      setDirty(true);
      renderArtboardBoxes();
      renderRegionLayersList();
    }
  }

  editingRegionId = null;
  backdrop.classList.add('is-hidden');
  backdrop.style.display = 'none';
}

function syncRegionLabelUI() {
  document.querySelectorAll('#region-label-group .design-seg-btn').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.label === regionDraftLabel);
  });
  document.getElementById('region-text-wrap').classList.toggle('is-hidden', regionDraftLabel !== 'text');
}

function renderRegionChips() {
  renderChipList('region-tags-chips', regionDraftTags, {
    isColor: false,
    onRemove: (idx) => {
      regionDraftTags.splice(idx, 1);
      renderRegionChips();
    },
  });
  renderChipList('region-palette-chips', regionDraftPalette, {
    isColor: true,
    onRemove: (idx) => {
      regionDraftPalette.splice(idx, 1);
      renderRegionChips();
    },
  });
}

function updateRegionCenteredBadge() {
  if (!activeDesign) return;
  const x = Number(document.getElementById('region-box-x').value) || 0;
  const y = Number(document.getElementById('region-box-y').value) || 0;
  const w = Math.max(4, Number(document.getElementById('region-box-w').value) || 16);
  const h = Math.max(4, Number(document.getElementById('region-box-h').value) || 16);
  const badge = document.getElementById('region-editor-centered-badge');
  try {
    const clamped = clampBoxToCanvas([x, y, x + w, y + h], activeDesign.width, activeDesign.height, 4);
    const c = centeredBox(clamped, activeDesign.width, activeDesign.height, 'region');
    badge.textContent = `yxyx [${c.join(',')}]`;
  } catch {
    badge.textContent = 'yxyx 超出画布';
  }
}

/* =========================================================================
   Event Binding & Public API
   ========================================================================= */

function addMetaTag(rawVal) {
  if (!activeDesign) return;
  const v = (rawVal || '').trim();
  if (!v) return;
  if (!activeDesign.summary.meta.includes(v)) {
    pushUndoSnapshot();
    activeDesign.summary.meta.push(v);
    setDirty(true);
    renderInspectorFields();
  }
}

function addSummaryPalette(rawVal) {
  if (!activeDesign) return;
  const v = (rawVal || '').trim();
  if (!v) return;
  if (!activeDesign.summary.palette.includes(v)) {
    pushUndoSnapshot();
    activeDesign.summary.palette.push(v);
    setDirty(true);
    renderInspectorFields();
  }
}

async function handleSaveActiveDesign() {
  if (!activeDesign) return;
  activeDesign = await persistDesignToStore(activeDesign);
  setDirty(false);
  cb.showToast?.('设计已保存');
}

async function handleImportToStudioClick() {
  if (!activeDesign) return;
  const res = validateDesignForCompile(activeDesign);
  if (!res.ok) {
    const first = res.errors[0];
    cb.showToast?.(first.message, 3800);
    if (first.field === 'summary.caption') {
      document.getElementById('design-summary-caption')?.focus();
    } else if (first.itemId) {
      openRegionEditor(first.itemId);
    }
    return;
  }

  activeDesign = await persistDesignToStore(activeDesign);
  setDirty(false);
  cb.onImportToStudio?.({
    compiledPrompt: res.compiled,
    width: activeDesign.width,
    height: activeDesign.height,
    designName: activeDesign.name,
  });
}

function bindEvents() {
  // Library search & actions
  document.getElementById('design-search').addEventListener('input', (e) => {
    searchQuery = e.target.value;
    renderDesignLibrary();
  });
  document.getElementById('btn-design-create').addEventListener('click', openCreateModal);
  document.getElementById('btn-design-empty-create').addEventListener('click', openCreateModal);
  document.getElementById('btn-design-import').addEventListener('click', openImportModal);
  document.getElementById('btn-design-empty-import').addEventListener('click', openImportModal);
  document.getElementById('btn-design-empty-example').addEventListener('click', async () => {
    const sample = normalizeDesign({
      ...cloneData(EXAMPLE_LAYOUT_DESIGN),
      id: generateDesignId(),
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    });
    const saved = await persistDesignToStore(sample);
    enterEditor(saved);
    cb.showToast?.('已加载官方示例设计');
  });

  // Create modal
  document.getElementById('btn-design-create-close').addEventListener('click', closeCreateModal);
  document.getElementById('btn-design-create-cancel').addEventListener('click', closeCreateModal);
  document.getElementById('design-create-backdrop').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeCreateModal();
  });
  document.getElementById('design-create-w').addEventListener('change', (e) => {
    e.target.value = String(alignCanvas16(e.target.value));
    syncCreatePresetChips();
  });
  document.getElementById('design-create-h').addEventListener('change', (e) => {
    e.target.value = String(alignCanvas16(e.target.value));
    syncCreatePresetChips();
  });
  document.getElementById('btn-design-create-swap').addEventListener('click', () => {
    const wEl = document.getElementById('design-create-w');
    const hEl = document.getElementById('design-create-h');
    const tmp = wEl.value;
    wEl.value = hEl.value;
    hEl.value = tmp;
    syncCreatePresetChips();
  });
  document.getElementById('btn-design-create-confirm').addEventListener('click', async () => {
    const name = document.getElementById('design-create-name').value.trim() || '未命名设计';
    const w = alignCanvas16(document.getElementById('design-create-w').value);
    const h = alignCanvas16(document.getElementById('design-create-h').value);
    const created = await persistDesignToStore(createBlankDesign({ name, width: w, height: h }));
    closeCreateModal();
    enterEditor(created);
  });

  // Import modal
  document.getElementById('btn-design-import-close').addEventListener('click', closeImportModal);
  document.getElementById('btn-design-import-cancel').addEventListener('click', closeImportModal);
  document.getElementById('design-import-backdrop').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeImportModal();
  });
  document.getElementById('design-import-json').addEventListener('input', updateImportPreview);
  document.getElementById('design-import-file').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    document.getElementById('design-import-json').value = text;
    const nameEl = document.getElementById('design-import-name');
    if (!nameEl.value.trim() || nameEl.value.startsWith('导入设计')) {
      nameEl.value = file.name.replace(/\.json$/i, '');
    }
    updateImportPreview();
  });
  document.getElementById('btn-design-import-confirm').addEventListener('click', async () => {
    const raw = document.getElementById('design-import-json').value;
    const name = document.getElementById('design-import-name').value.trim() || '导入的布局设计';
    const w = alignCanvas16(document.getElementById('design-import-w').value);
    const h = alignCanvas16(document.getElementById('design-import-h').value);
    try {
      const parsed = parseImportedLayoutJson(raw, { name, width: w, height: h });
      const saved = await persistDesignToStore(parsed);
      closeImportModal();
      enterEditor(saved);
      cb.showToast?.('已导入布局设计');
    } catch (err) {
      const statusEl = document.getElementById('design-import-status');
      statusEl.classList.remove('is-hidden', 'is-ok');
      statusEl.classList.add('is-error');
      statusEl.textContent = err.message || '导入失败';
    }
  });

  // Export modal
  document.getElementById('btn-design-export-close').addEventListener('click', closeExportModal);
  document.getElementById('btn-design-export-done').addEventListener('click', closeExportModal);
  document.getElementById('design-export-backdrop').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeExportModal();
  });
  document.querySelectorAll('#design-export-mode-group .design-seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      exportMode = btn.dataset.exportMode;
      renderExportContent();
    });
  });
  document.getElementById('btn-design-export-copy').addEventListener('click', async () => {
    const text = document.getElementById('design-export-textarea').value;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.getElementById('design-export-textarea');
      ta.select();
      document.execCommand('copy');
    }
    cb.showToast?.('已复制 JSON');
  });
  document.getElementById('btn-design-export-download').addEventListener('click', () => {
    const text = document.getElementById('design-export-textarea').value;
    if (!text || !exportTargetDesign) return;
    const blob = new Blob([text + '\n'], { type: 'application/json; charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const suffix = exportMode === 'draft' ? 'draft' : 'prompt';
    a.download = `${exportTargetDesign.name || 'moss-layout'}_${suffix}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  // Region editor modal
  document.getElementById('btn-region-editor-close').addEventListener('click', () => closeRegionEditor(true));
  document.getElementById('btn-region-editor-done').addEventListener('click', () => closeRegionEditor(true));
  document.getElementById('region-editor-backdrop').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeRegionEditor(true);
  });
  document.getElementById('btn-region-editor-delete').addEventListener('click', () => {
    const targetId = editingRegionId;
    closeRegionEditor(false);
    if (targetId) deleteRegionById(targetId);
  });
  document.querySelectorAll('#region-label-group .design-seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      regionDraftLabel = btn.dataset.label;
      syncRegionLabelUI();
    });
  });
  ['region-box-x', 'region-box-y', 'region-box-w', 'region-box-h'].forEach((id) => {
    document.getElementById(id).addEventListener('input', updateRegionCenteredBadge);
  });

  const addRegionTag = () => {
    const inp = document.getElementById('region-tags-input');
    const v = inp.value.trim();
    if (v && !regionDraftTags.includes(v)) {
      regionDraftTags.push(v);
      renderRegionChips();
    }
    inp.value = '';
  };
  document.getElementById('btn-region-tag-add').addEventListener('click', addRegionTag);
  document.getElementById('region-tags-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addRegionTag();
    }
  });

  const addRegionPalette = () => {
    const inp = document.getElementById('region-palette-input');
    const v = inp.value.trim();
    if (v && !regionDraftPalette.includes(v)) {
      regionDraftPalette.push(v);
      renderRegionChips();
    }
    inp.value = '';
  };
  document.getElementById('region-palette-picker').addEventListener('input', (e) => {
    document.getElementById('region-palette-input').value = e.target.value.toUpperCase();
  });
  document.getElementById('btn-region-palette-add').addEventListener('click', addRegionPalette);
  document.getElementById('region-palette-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addRegionPalette();
    }
  });

  // Editor toolbar
  document.getElementById('btn-design-back').addEventListener('click', async () => {
    if (dirty && activeDesign) {
      activeDesign = await persistDesignToStore(activeDesign);
      setDirty(false);
    }
    exitEditorToLibrary();
  });
  document.getElementById('btn-design-undo').addEventListener('click', performUndo);
  document.getElementById('btn-design-redo').addEventListener('click', performRedo);
  document.getElementById('btn-design-zoom-out').addEventListener('click', () => {
    zoom = Math.max(0.25, Number((zoom - 0.15).toFixed(2)));
    applyArtboardTransform();
  });
  document.getElementById('btn-design-zoom-in').addEventListener('click', () => {
    zoom = Math.min(3.0, Number((zoom + 0.15).toFixed(2)));
    applyArtboardTransform();
  });
  document.getElementById('btn-design-zoom-fit').addEventListener('click', () => {
    zoom = 1.0;
    panX = 0;
    panY = 0;
    fitArtboardToViewport();
  });
  document.getElementById('btn-design-snap').addEventListener('click', (e) => {
    snap16 = !snap16;
    e.currentTarget.classList.toggle('is-active', snap16);
    e.currentTarget.setAttribute('aria-pressed', snap16 ? 'true' : 'false');
  });
  document.getElementById('btn-design-grid').addEventListener('click', (e) => {
    showGrid = !showGrid;
    e.currentTarget.classList.toggle('is-active', showGrid);
    e.currentTarget.setAttribute('aria-pressed', showGrid ? 'true' : 'false');
    document.getElementById('design-artboard-grid').classList.toggle('is-hidden', !showGrid);
  });

  // Artboard pointer events
  const artboard = document.getElementById('design-artboard');
  const viewport = document.getElementById('design-viewport');
  artboard.addEventListener('pointerdown', startArtboardPointerGesture);
  viewport.addEventListener('wheel', (ev) => {
    if (!activeDesign || !ev.ctrlKey) return;
    ev.preventDefault();
    const delta = ev.deltaY < 0 ? 0.1 : -0.1;
    zoom = Math.max(0.25, Math.min(3.0, Number((zoom + delta).toFixed(2))));
    applyArtboardTransform();
  }, { passive: false });

  window.addEventListener('pointermove', handleGlobalPointerMove);
  window.addEventListener('pointerup', handleGlobalPointerUp);
  window.addEventListener('pointercancel', handleGlobalPointerUp);

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => {
      if (activeDesign && state.view === 'design') {
        fitArtboardToViewport();
      }
    }).observe(viewport);
  }

  // Right inspector global inputs
  document.getElementById('design-edit-name').addEventListener('input', (e) => {
    if (!activeDesign) return;
    activeDesign.name = e.target.value;
    setDirty(true);
  });
  const applyNewCanvasDims = (nw, nh) => {
    if (!activeDesign) return;
    const w = alignCanvas16(nw);
    const h = alignCanvas16(nh);
    if (w === activeDesign.width && h === activeDesign.height) {
      renderInspectorFields();
      return;
    }
    pushUndoSnapshot();
    activeDesign.width = w;
    activeDesign.height = h;
    for (const item of activeDesign.items) {
      item.bbox = clampBoxToCanvas(item.bbox, w, h, 4);
    }
    setDirty(true);
    renderEditorAll();
    fitArtboardToViewport();
  };
  document.getElementById('design-edit-w').addEventListener('change', (e) => {
    if (activeDesign) applyNewCanvasDims(e.target.value, activeDesign.height);
  });
  document.getElementById('design-edit-h').addEventListener('change', (e) => {
    if (activeDesign) applyNewCanvasDims(activeDesign.width, e.target.value);
  });
  document.getElementById('btn-design-swap-wh').addEventListener('click', () => {
    if (activeDesign) applyNewCanvasDims(activeDesign.height, activeDesign.width);
  });
  document.getElementById('design-summary-caption').addEventListener('input', (e) => {
    if (!activeDesign) return;
    activeDesign.summary.caption = e.target.value;
    updateDesignCjkWarning('design-summary-cjk-warning', e.target.value);
    setDirty(true);
  });
  document.getElementById('region-caption-input').addEventListener('input', (e) => {
    updateDesignCjkWarning('region-caption-cjk-warning', e.target.value);
  });

  document.querySelectorAll('#design-canvas-type-group .design-seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (!activeDesign) return;
      pushUndoSnapshot();
      activeDesign.summary.canvas = btn.dataset.canvas;
      setDirty(true);
      renderInspectorFields();
    });
  });

  document.getElementById('btn-design-meta-add').addEventListener('click', () => {
    const inp = document.getElementById('design-meta-input');
    addMetaTag(inp.value);
    inp.value = '';
  });
  document.getElementById('design-meta-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addMetaTag(e.target.value);
      e.target.value = '';
    }
  });
  document.querySelectorAll('#design-meta-suggestions .design-suggest-chip').forEach((btn) => {
    btn.addEventListener('click', () => addMetaTag(btn.dataset.meta));
  });

  document.getElementById('design-palette-picker').addEventListener('input', (e) => {
    document.getElementById('design-palette-input').value = e.target.value.toUpperCase();
  });
  document.getElementById('btn-design-palette-add').addEventListener('click', () => {
    const inp = document.getElementById('design-palette-input');
    addSummaryPalette(inp.value);
    inp.value = '';
  });
  document.getElementById('design-palette-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addSummaryPalette(e.target.value);
      e.target.value = '';
    }
  });

  document.getElementById('btn-design-add-region').addEventListener('click', () => {
    if (!activeDesign) return;
    pushUndoSnapshot();
    const w = Math.max(64, Math.round(activeDesign.width * 0.35 / 16) * 16);
    const h = Math.max(64, Math.round(activeDesign.height * 0.35 / 16) * 16);
    const offset = (activeDesign.items.length % 5) * 24;
    const x1 = Math.min(activeDesign.width - w, Math.round((activeDesign.width - w) / 2) + offset);
    const y1 = Math.min(activeDesign.height - h, Math.round((activeDesign.height - h) / 2) + offset);
    const item = {
      id: generateItemId(),
      label: 'object',
      caption: '',
      text: '',
      tags: [],
      palette: [],
      bbox: [x1, y1, x1 + w, y1 + h],
    };
    activeDesign.items.push(item);
    selectedItemId = item.id;
    setDirty(true);
    renderArtboardBoxes();
    renderRegionLayersList();
    openRegionEditor(item.id);
  });

  // Footer actions
  document.getElementById('btn-design-save').addEventListener('click', handleSaveActiveDesign);
  document.getElementById('btn-design-export-current').addEventListener('click', () => {
    if (activeDesign) openExportModal(activeDesign);
  });
  document.getElementById('btn-design-to-studio').addEventListener('click', handleImportToStudioClick);

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && activeDesign && state.view === 'design') {
      const tag = document.activeElement?.tagName;
      if (tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') {
        spacePressed = true;
        document.getElementById('design-artboard')?.classList.add('is-panning');
      }
    }

    if (state.view !== 'design' || !activeDesign) return;
    const tag = document.activeElement?.tagName;
    const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      handleSaveActiveDesign();
      return;
    }
    if (inInput) return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) performRedo();
      else performUndo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      performRedo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'd' && selectedItemId) {
      e.preventDefault();
      const src = activeDesign.items.find((it) => it.id === selectedItemId);
      if (src) {
        pushUndoSnapshot();
        const copy = cloneData(src);
        copy.id = generateItemId();
        copy.bbox = clampBoxToCanvas(
          [src.bbox[0] + 16, src.bbox[1] + 16, src.bbox[2] + 16, src.bbox[3] + 16],
          activeDesign.width,
          activeDesign.height,
          4
        );
        activeDesign.items.push(copy);
        selectedItemId = copy.id;
        setDirty(true);
        renderArtboardBoxes();
        renderRegionLayersList();
      }
      return;
    }
    if ((e.key === 'Delete' || e.key === 'Backspace') && selectedItemId) {
      e.preventDefault();
      deleteRegionById(selectedItemId);
      return;
    }
    if (e.key === 'Enter' && selectedItemId) {
      e.preventDefault();
      openRegionEditor(selectedItemId);
      return;
    }
    if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key) && selectedItemId) {
      e.preventDefault();
      const item = activeDesign.items.find((it) => it.id === selectedItemId);
      if (!item) return;
      pushUndoSnapshot();
      const step = e.shiftKey ? 16 : 1;
      const dx = e.key === 'ArrowLeft' ? -step : e.key === 'ArrowRight' ? step : 0;
      const dy = e.key === 'ArrowUp' ? -step : e.key === 'ArrowDown' ? step : 0;
      const [x1, y1, x2, y2] = item.bbox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const nx1 = Math.max(0, Math.min(activeDesign.width - bw, x1 + dx));
      const ny1 = Math.max(0, Math.min(activeDesign.height - bh, y1 + dy));
      item.bbox = [nx1, ny1, nx1 + bw, ny1 + bh];
      setDirty(true);
      renderArtboardBoxes();
      renderRegionLayersList();
    }
  });

  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space') {
      spacePressed = false;
      document.getElementById('design-artboard')?.classList.remove('is-panning');
    }
  });
}

export async function initDesignStudio(callbacks) {
  cb = { ...cb, ...callbacks };
  bindEvents();
  await loadAllDesigns();
  syncSubViewVisibility();
  renderDesignLibrary();
}

export async function onDesignViewActivated() {
  if (!activeDesign) {
    await loadAllDesigns();
    renderDesignLibrary();
  } else {
    requestAnimationFrame(fitArtboardToViewport);
  }
  syncSubViewVisibility();
}

export function handleDesignInspectorToggle() {
  if (!activeDesign) return;
  state.designInspectorOpen = !state.designInspectorOpen;
  syncSubViewVisibility();
  setTimeout(() => fitArtboardToViewport(), 260);
}

export function isDesignEditorActive() {
  return Boolean(activeDesign);
}

export function closeDesignModals() {
  closeCreateModal();
  closeImportModal();
  closeExportModal();
  closeRegionEditor(true);
}
