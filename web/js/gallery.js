import { deleteGalleryItem, fetchGallery } from './api.js';
import { state } from './state.js';

let currentDetailItem = null;

export async function loadGalleryPage(page = state.gallery.page, onOpenDetail) {
  const grid = document.getElementById('gallery-grid');
  const empty = document.getElementById('gallery-empty');
  const summary = document.getElementById('gallery-summary');
  const pagination = document.getElementById('gallery-pagination');
  const pageInfo = document.getElementById('gallery-page-info');

  try {
    const data = await fetchGallery(page, state.gallery.pageSize, state.gallery.query);
    state.gallery.items = data.items || [];
    state.gallery.page = data.page || 1;
    state.gallery.total = data.total || 0;
    state.gallery.totalPages = data.total_pages || 1;

    summary.textContent = `${state.gallery.total} 张图像`;
    grid.innerHTML = '';

    if (state.gallery.items.length === 0) {
      empty.classList.remove('is-hidden');
      pagination.classList.add('is-hidden');
      return;
    }

    empty.classList.add('is-hidden');
    if (state.gallery.totalPages > 1) {
      pagination.classList.remove('is-hidden');
      pageInfo.textContent = `${state.gallery.page} / ${state.gallery.totalPages}`;
      document.getElementById('btn-gallery-prev').disabled = state.gallery.page <= 1;
      document.getElementById('btn-gallery-next').disabled = state.gallery.page >= state.gallery.totalPages;
    } else {
      pagination.classList.add('is-hidden');
    }

    for (const item of state.gallery.items) {
      const card = document.createElement('article');
      card.className = 'content-card';

      const thumb = document.createElement('div');
      thumb.className = 'card-thumb-box';
      const img = document.createElement('img');
      img.loading = 'lazy';
      img.src = item.url;
      img.alt = item.filename;
      thumb.appendChild(img);

      if (item.width && item.height) {
        const badge = document.createElement('span');
        badge.className = 'card-badge-corner tabular-nums';
        badge.textContent = `${item.width}×${item.height}`;
        thumb.appendChild(badge);
      }

      const paramBtn = document.createElement('button');
      paramBtn.type = 'button';
      paramBtn.className = 'card-param-pill';
      paramBtn.textContent = '参数';
      paramBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        onOpenDetail?.(item);
      });
      thumb.appendChild(paramBtn);

      const body = document.createElement('div');
      body.className = 'card-body';

      const promptText = item.meta?.prompts?.positive || item.filename;
      const title = document.createElement('h3');
      title.className = 'card-title';
      title.textContent = promptText;
      title.title = promptText;

      const sub = document.createElement('p');
      sub.className = 'card-sub tabular-nums';
      const steps = item.meta?.sampling?.steps ? `${item.meta.sampling.steps} 步` : '';
      const seed = item.meta?.sampling?.seed !== undefined ? `Seed ${item.meta.sampling.seed}` : '';
      const totalMs = item.meta?.timings_ms?.total ? `${(item.meta.timings_ms.total / 1000).toFixed(1)}s` : '';
      sub.textContent = [steps, seed, totalMs].filter(Boolean).join(' · ') || item.filename;

      body.append(title, sub);
      card.append(thumb, body);
      card.addEventListener('click', () => onOpenDetail?.(item));
      grid.appendChild(card);
    }
  } catch (err) {
    summary.textContent = err.message || '加载图库失败';
  }
}

async function copyText(text) {
  if (!text) return false;
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback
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

function addMetaBlock(container, label, value, copyOpts = null) {
  const hasVal = value !== undefined && value !== null && value !== '';
  if (!hasVal && !copyOpts) return;

  const block = document.createElement('div');
  block.className = 'meta-block';

  const head = document.createElement('div');
  head.className = 'meta-block-head';

  const lbl = document.createElement('div');
  lbl.className = 'meta-block-label';
  lbl.textContent = label;
  head.appendChild(lbl);

  if (copyOpts) {
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'meta-copy-btn';
    copyBtn.textContent = '复制';
    copyBtn.disabled = !hasVal;
    copyBtn.addEventListener('click', async () => {
      if (!hasVal) return;
      const ok = await copyText(String(value));
      if (ok) {
        copyBtn.textContent = '已复制';
        copyOpts.onCopied?.(label);
        setTimeout(() => { copyBtn.textContent = '复制'; }, 1500);
      }
    });
    head.appendChild(copyBtn);
  }

  const val = document.createElement('div');
  val.className = 'meta-block-value';
  val.textContent = hasVal ? String(value) : '（空）';

  block.append(head, val);
  container.appendChild(block);
}

export function openDetailModal(item, { onReimport, onEdit, onDeleted, onToast }) {
  currentDetailItem = item;
  const backdrop = document.getElementById('detail-modal-backdrop');
  const img = document.getElementById('detail-img');
  const fname = document.getElementById('detail-filename');
  const dims = document.getElementById('detail-dims');
  const metaBody = document.getElementById('detail-meta-body');
  const dlBtn = document.getElementById('btn-detail-download');
  const reimportBtn = document.getElementById('btn-reimport-meta');
  const editBtn = document.getElementById('btn-detail-edit');
  const deleteBtn = document.getElementById('btn-detail-delete');

  img.src = item.url;
  fname.textContent = item.filename || 'image.png';
  dims.textContent = (item.width && item.height) ? `${item.width} × ${item.height}` : '';
  dlBtn.href = item.url;
  dlBtn.download = item.filename || 'cmoss_output.png';

  metaBody.innerHTML = '';
  const m = item.meta;
  if (m && typeof m === 'object' && Object.keys(m).length > 0) {
    const copyCb = { onCopied: (lbl) => onToast?.(`已复制${lbl}`) };
    addMetaBlock(metaBody, '正向提示词 (Positive)', m.prompts?.positive ?? '', copyCb);
    if (m.dual_cfg?.enabled) {
      addMetaBlock(metaBody, '质量引导词 (Quality)', m.prompts?.quality ?? '', copyCb);
    }
    addMetaBlock(metaBody, '负向提示词 (Negative)', m.prompts?.negative ?? '', copyCb);

    const samp = m.sampling || {};
    const cfgStr = m.dual_cfg?.enabled
      ? `Dual CFG (${m.dual_cfg.style || 'regular'}): desc=${m.dual_cfg.cfg_desc}, qual=${m.dual_cfg.cfg_qual}`
      : `CFG=${m.dual_cfg?.cfg_desc ?? '-'}`;
    addMetaBlock(
      metaBody,
      '采样参数',
      `${samp.sampler || 'euler'} / ${samp.scheduler || 'simple'} · ${samp.steps || '-'} 步 · ${cfgStr} · Seed ${samp.seed ?? '-'}` +
      (Array.isArray(samp.skip_layers) && samp.skip_layers.length ? ` · Skip ${samp.skip_layers.join(',')}` : '')
    );

    const ditPath = m.models?.dit?.path || '';
    const tePath = m.models?.text_encoder?.path || '';
    const vaePath = m.models?.vae?.path || '';
    const base = (p) => (p ? p.split(/[/\\]/).pop() : '-');
    addMetaBlock(metaBody, '模型配置', `DiT: ${base(ditPath)}\nTE: ${base(tePath)}\nVAE: ${base(vaePath)}`);

    if (Array.isArray(m.loras) && m.loras.length > 0) {
      addMetaBlock(
        metaBody,
        'LoRA 列表',
        m.loras.map((l) => `${base(l.path)} (strength=${l.strength})`).join('\n')
      );
    }

    if (m.timings_ms) {
      const t = m.timings_ms;
      addMetaBlock(
        metaBody,
        '推理耗时 & 后端',
        `总耗时 ${(t.total / 1000).toFixed(2)}s (TE ${(t.text_encoder / 1000).toFixed(2)}s${t.te_cache_hit ? ' [缓存]' : ''}, DiT ${(t.dit / 1000).toFixed(2)}s, VAE ${(t.vae / 1000).toFixed(2)}s) · ${m.backend || 'sm_70'}`
      );
    }
    reimportBtn.disabled = false;
  } else {
    addMetaBlock(metaBody, '元数据', '无元数据');
    reimportBtn.disabled = true;
  }

  deleteBtn.classList.toggle('is-hidden', !item.id);
  reimportBtn.onclick = () => {
    if (m) {
      backdrop.classList.add('is-hidden');
      onReimport?.(m);
    }
  };
  if (editBtn) {
    editBtn.onclick = () => {
      backdrop.classList.add('is-hidden');
      onEdit?.(item);
    };
  }
  deleteBtn.onclick = async () => {
    if (!item.id) return;
    await deleteGalleryItem(item.id);
    backdrop.classList.add('is-hidden');
    onDeleted?.();
  };

  backdrop.classList.remove('is-hidden');
  metaBody.scrollTop = 0;
}

export function closeDetailModal() {
  document.getElementById('detail-modal-backdrop').classList.add('is-hidden');
  currentDetailItem = null;
}
