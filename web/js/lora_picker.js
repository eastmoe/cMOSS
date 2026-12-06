import { state } from './state.js';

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
        thumb.innerHTML = '';
        const mono = document.createElement('div');
        mono.className = 'card-monogram';
        mono.innerHTML = `<span>${initialsOf(l.name)}</span><small>无预览图</small>`;
        thumb.appendChild(mono);
      });
      thumb.appendChild(img);
    } else {
      const mono = document.createElement('div');
      mono.className = 'card-monogram';
      mono.innerHTML = `<span>${initialsOf(l.name)}</span><small>无预览图</small>`;
      thumb.appendChild(mono);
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
