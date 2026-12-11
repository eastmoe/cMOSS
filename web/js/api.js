// REST & SSE Client for cMOSS Server

export async function fetchModels(refresh = false) {
  const url = refresh ? '/api/models?refresh=1' : '/api/models';
  const res = await fetch(url);
  if (!res.ok) throw new Error(`加载模型列表失败 (${res.status})`);
  return res.json();
}

export async function fetchLoraInfoText(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`加载 LoRA 资料失败 (${res.status})`);
  return res.text();
}

export async function fetchSystemStatus() {
  const res = await fetch('/api/system');
  if (!res.ok) throw new Error(`获取系统状态失败 (${res.status})`);
  return res.json();
}

export async function clearPromptCache() {
  const res = await fetch('/api/system/clear-cache', { method: 'POST' });
  if (!res.ok) throw new Error(`清空缓存失败 (${res.status})`);
  return res.json();
}

export async function restartServer() {
  const res = await fetch('/api/system/restart', { method: 'POST' });
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || `重启服务失败 (${res.status})`);
  return data;
}

export async function shutdownServer() {
  const res = await fetch('/api/system/shutdown', { method: 'POST' });
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || `关闭服务失败 (${res.status})`);
  return data;
}

export async function polishPrompt({ prompt, field_type = 'positive' }, signal) {
  const res = await fetch('/api/ai/polish', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt, field_type }),
    signal,
  });
  let data = {};
  try {
    data = await res.json();
  } catch {
    // Ignore non-JSON body
  }
  if (!res.ok) {
    throw new Error(data.message || `AI 润色失败 (${res.status})`);
  }
  return data;
}

export async function submitGeneration(payload) {
  const res = await fetch('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || `提交生成任务失败 (${res.status})`);
  }
  return data;
}

export async function cancelGeneration(jobId = '') {
  const res = await fetch('/api/cancel', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(jobId ? { job_id: jobId } : {}),
  });
  if (!res.ok) throw new Error(`取消任务失败 (${res.status})`);
  return res.json();
}

export async function fetchGallery(page = 1, pageSize = 24, query = '') {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  if (query.trim()) params.set('q', query.trim());
  const res = await fetch(`/api/gallery?${params.toString()}`);
  if (!res.ok) throw new Error(`加载图库失败 (${res.status})`);
  return res.json();
}

export async function deleteGalleryItem(id) {
  const params = new URLSearchParams({ id });
  const res = await fetch(`/api/gallery?${params.toString()}`, { method: 'DELETE' });
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || `删除失败 (${res.status})`);
  return data;
}

export async function fetchDesigns() {
  const res = await fetch('/api/designs');
  if (!res.ok) {
    const err = new Error(`加载设计列表失败 (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export async function saveDesign(design) {
  const res = await fetch('/api/designs', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(design),
  });
  let data = {};
  try {
    data = await res.json();
  } catch {
    // Ignore non-JSON body
  }
  if (!res.ok) {
    const err = new Error(data.message || `保存设计失败 (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export async function deleteDesign(id) {
  const params = new URLSearchParams({ id });
  const res = await fetch(`/api/designs?${params.toString()}`, { method: 'DELETE' });
  let data = {};
  try {
    data = await res.json();
  } catch {
    // Ignore non-JSON body
  }
  if (!res.ok) {
    const err = new Error(data.message || `删除设计失败 (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export function subscribeJobEvents(jobId, handlers) {
  const es = new EventSource(`/api/events?job_id=${encodeURIComponent(jobId)}`);
  const bind = (name, fn) => {
    if (!fn) return;
    es.addEventListener(name, (ev) => {
      // A native EventSource connection error has no server payload.
      if (typeof ev.data !== 'string') return;
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch {
        return;
      }
      fn(data);
    });
  };
  bind('queued', handlers.onQueued);
  bind('stage_change', handlers.onStageChange);
  bind('step_progress', handlers.onStepProgress);
  bind('completed', (data) => {
    es.close();
    handlers.onCompleted?.(data);
  });
  bind('cancelled', (data) => {
    es.close();
    handlers.onCancelled?.(data);
  });
  bind('error', (data) => {
    es.close();
    handlers.onError?.(data);
  });
  es.onerror = (ev) => {
    if (typeof ev.data === 'string') return;
    if (es.readyState === EventSource.CLOSED) {
      handlers.onError?.({ message: '无法连接任务进度' });
    } else {
      handlers.onReconnecting?.();
    }
  };
  return es;
}
