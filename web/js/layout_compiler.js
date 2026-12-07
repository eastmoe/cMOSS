// MOSS-Image Layout Compiler & Parser
// Exact parity with MOSS-Image's official compile_prompt.py and references/layout.md

export const CANVAS_TYPES = ['single', 'multi_panel', 'collage'];
export const ITEM_LABELS = ['object', 'character', 'text'];

export const PRESET_CANVAS_SIZES = [
  { label: '1:1 · 1024×1024', width: 1024, height: 1024, ratio: '1:1' },
  { label: '3:2 · 1536×1024', width: 1536, height: 1024, ratio: '3:2' },
  { label: '2:3 · 1024×1536', width: 1024, height: 1536, ratio: '2:3' },
  { label: '16:9 · 1344×768', width: 1344, height: 768, ratio: '16:9' },
  { label: '9:16 · 768×1344', width: 768, height: 1344, ratio: '9:16' },
  { label: '4:3 · 1152×896', width: 1152, height: 896, ratio: '4:3' },
  { label: '3:4 · 896×1152', width: 896, height: 1152, ratio: '3:4' },
  { label: '5:3 · 1280×768', width: 1280, height: 768, ratio: '5:3' },
  { label: '3:5 · 768×1280', width: 768, height: 1280, ratio: '3:5' },
];

export const EXAMPLE_LAYOUT_DESIGN = {
  id: 'example-ceramic-cup',
  name: '陶瓷杯品牌海报（官方示例）',
  width: 1536,
  height: 1024,
  summary: {
    meta: ['product campaign', 'studio photography'],
    canvas: 'single',
    palette: ['#F5EFE6', '#1B4332'],
    caption:
      'A warm studio campaign for a handmade ceramic cup, with an ivory backdrop, soft side lighting and restrained dark-green typography. Keep the ceramic texture tactile and the composition calm.',
  },
  items: [
    {
      id: 'item-cup-1',
      label: 'object',
      caption:
        'An ivory ceramic cup with a rounded handle, fine speckled glaze and a soft contact shadow, photographed at a three-quarter angle.',
      bbox: [176, 224, 800, 864],
      tags: [],
      palette: [],
      text: '',
    },
    {
      id: 'item-title-2',
      label: 'text',
      caption:
        'Large dark-green Chinese title in crisp, moderately heavy lettering, with generous spacing and no backing panel.',
      text: '把日常，过成诗。',
      bbox: [928, 272, 1408, 448],
      tags: [],
      palette: [],
    },
    {
      id: 'item-copy-3',
      label: 'text',
      caption:
        'Smaller dark-green Chinese supporting copy, comfortably legible on two lines.',
      text: '一杯温暖\n一刻从容',
      bbox: [928, 512, 1376, 656],
      tags: [],
      palette: [],
    },
  ],
};

export function generateDesignId() {
  const ts = Date.now().toString(36);
  const rand = Math.random().toString(36).slice(2, 8);
  return `design_${ts}_${rand}`;
}

export function generateItemId() {
  const ts = Date.now().toString(36);
  const rand = Math.random().toString(36).slice(2, 7);
  return `item_${ts}_${rand}`;
}

export function alignCanvas16(v) {
  const num = Number.isFinite(Number(v)) ? Number(v) : 1024;
  const rounded = Math.round(num / 16) * 16;
  return Math.max(256, Math.min(4096, rounded));
}

export function alignCanvas32(v) {
  const num = Number.isFinite(Number(v)) ? Number(v) : 1024;
  const rounded = Math.round(num / 32) * 32;
  return Math.max(512, Math.min(4096, rounded));
}

export function round9(v) {
  return Math.round(v * 1e9) / 1e9;
}

function isPlainObject(val) {
  return Boolean(val) && typeof val === 'object' && !Array.isArray(val);
}

function isFiniteNumber(val) {
  return typeof val === 'number' && Number.isFinite(val);
}

function isPositiveInt16(val) {
  return Number.isInteger(val) && val > 0 && val % 16 === 0;
}

function requireCond(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

function checkFields(obj, allowed, required, location) {
  requireCond(isPlainObject(obj), `${location} must be an object`);
  const keys = Object.keys(obj);
  const unknown = keys.filter((k) => !allowed.has(k)).sort();
  const missing = [...required].filter((k) => !(k in obj)).sort();
  requireCond(unknown.length === 0, `${location}: unknown fields ${JSON.stringify(unknown)}`);
  requireCond(missing.length === 0, `${location}: missing fields ${JSON.stringify(missing)}`);
}

function checkNonEmptyText(value, location) {
  requireCond(typeof value === 'string' && value.trim().length > 0, `${location} must be nonempty text`);
}

function checkStringArray(value, location) {
  requireCond(Array.isArray(value), `${location} must be an array`);
  for (let i = 0; i < value.length; i++) {
    checkNonEmptyText(value[i], `${location}[${i}]`);
  }
}

export function centeredBox(box, width, height, location = 'bbox') {
  requireCond(Array.isArray(box) && box.length === 4, `${location} must be [x1,y1,x2,y2]`);
  requireCond(box.every(isFiniteNumber), `${location} must contain four finite numbers`);
  const [x1, y1, x2, y2] = box;
  requireCond(x1 < x2 && y1 < y2, `${location} must have positive width and height`);
  requireCond(
    0 <= x1 && x1 < x2 && x2 <= width && 0 <= y1 && y1 < y2 && y2 <= height,
    `${location} exceeds the ${width}x${height} canvas`
  );

  const halfW = Math.trunc(width / 2);
  const halfH = Math.trunc(height / 2);
  const result = [
    Math.floor(round9(y1)) - halfH,
    Math.floor(round9(x1)) - halfW,
    Math.ceil(round9(y2)) - halfH,
    Math.ceil(round9(x2)) - halfW,
  ];
  requireCond(
    result[0] < result[2] && result[1] < result[3],
    `${location} is too small at export precision`
  );
  return result;
}

export function clampBoxToCanvas(box, width, height, minSize = 16) {
  const safeW = Math.max(minSize, Number(width) || 1024);
  const safeH = Math.max(minSize, Number(height) || 1024);
  let [x1, y1, x2, y2] = Array.isArray(box) && box.length === 4
    ? box.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0))
    : [0, 0, minSize, minSize];

  if (x1 > x2) [x1, x2] = [x2, x1];
  if (y1 > y2) [y1, y2] = [y2, y1];

  x1 = Math.max(0, Math.min(safeW - minSize, Math.round(x1)));
  y1 = Math.max(0, Math.min(safeH - minSize, Math.round(y1)));
  x2 = Math.max(x1 + minSize, Math.min(safeW, Math.round(x2)));
  y2 = Math.max(y1 + minSize, Math.min(safeH, Math.round(y2)));
  return [x1, y1, x2, y2];
}

function cleanStringList(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const v of list) {
    if (typeof v === 'string') {
      const t = v.trim();
      if (t) out.push(t);
    }
  }
  return out;
}

export function normalizeDesign(raw) {
  const src = isPlainObject(raw) ? raw : {};
  const width = isPositiveInt16(src.width) ? src.width : alignCanvas16(src.width || 1024);
  const height = isPositiveInt16(src.height) ? src.height : alignCanvas16(src.height || 1024);
  const rawSummary = isPlainObject(src.summary) ? src.summary : {};
  const canvas = CANVAS_TYPES.includes(rawSummary.canvas) ? rawSummary.canvas : 'single';
  const now = new Date().toISOString();

  const rawItems = Array.isArray(src.items) ? src.items : [];
  const seenIds = new Set();
  const items = rawItems.map((it) => {
    const item = isPlainObject(it) ? it : {};
    let id = typeof item.id === 'string' && item.id.trim() ? item.id.trim() : generateItemId();
    while (seenIds.has(id)) {
      id = generateItemId();
    }
    seenIds.add(id);

    const label = ITEM_LABELS.includes(item.label) ? item.label : 'object';
    return {
      id,
      label,
      caption: typeof item.caption === 'string' ? item.caption : '',
      text: typeof item.text === 'string' ? item.text : '',
      tags: cleanStringList(item.tags),
      palette: cleanStringList(item.palette),
      bbox: clampBoxToCanvas(item.bbox, width, height, 4),
    };
  });

  const safeId = typeof src.id === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(src.id)
    ? src.id
    : generateDesignId();

  return {
    id: safeId,
    name: typeof src.name === 'string' && src.name.trim() ? src.name.trim() : '未命名设计',
    width,
    height,
    summary: {
      caption: typeof rawSummary.caption === 'string' ? rawSummary.caption : '',
      canvas,
      meta: cleanStringList(rawSummary.meta),
      palette: cleanStringList(rawSummary.palette),
    },
    items,
    created_at: typeof src.created_at === 'string' && src.created_at ? src.created_at : now,
    updated_at: typeof src.updated_at === 'string' && src.updated_at ? src.updated_at : now,
  };
}

export function createBlankDesign({ name = '未命名设计', width = 1024, height = 1024 } = {}) {
  const now = new Date().toISOString();
  return normalizeDesign({
    id: generateDesignId(),
    name,
    width: alignCanvas16(width),
    height: alignCanvas16(height),
    summary: {
      caption: '',
      canvas: 'single',
      meta: [],
      palette: [],
    },
    items: [],
    created_at: now,
    updated_at: now,
  });
}

export function buildDraftJson(design) {
  const d = normalizeDesign(design);
  const summary = {
    caption: d.summary.caption,
  };
  if (d.summary.meta.length > 0) summary.meta = [...d.summary.meta];
  if (CANVAS_TYPES.includes(d.summary.canvas)) summary.canvas = d.summary.canvas;
  if (d.summary.palette.length > 0) summary.palette = [...d.summary.palette];

  const items = d.items.map((item) => {
    const out = {
      label: item.label,
      caption: item.caption,
      bbox: [...item.bbox],
    };
    if (item.label === 'text' || (typeof item.text === 'string' && item.text.trim().length > 0)) {
      out.text = item.text;
    }
    if (item.tags.length > 0) out.tags = [...item.tags];
    if (item.palette.length > 0) out.palette = [...item.palette];
    return out;
  });

  return {
    width: d.width,
    height: d.height,
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    summary,
    items,
  };
}

const ROOT_FIELDS = new Set(['width', 'height', 'bbox_coord_space', 'bbox_format', 'summary', 'items']);
const SUMMARY_ALLOWED = new Set(['caption', 'meta', 'canvas', 'palette']);
const SUMMARY_REQUIRED = new Set(['caption']);
const ITEM_ALLOWED = new Set(['label', 'caption', 'bbox', 'text', 'tags', 'palette']);
const ITEM_REQUIRED = new Set(['label', 'caption', 'bbox']);

export function compileLayoutDraft(draft) {
  requireCond(isPlainObject(draft), 'Draft must be a JSON object');
  if ('caption' in draft) {
    checkFields(draft, new Set(['caption']), new Set(['caption']), 'Caption draft');
    checkNonEmptyText(draft.caption, 'caption');
    return draft.caption;
  }

  checkFields(draft, ROOT_FIELDS, ROOT_FIELDS, 'Layout draft');
  const { width, height } = draft;
  requireCond(isPositiveInt16(width), 'width must be a positive integer multiple of 16');
  requireCond(isPositiveInt16(height), 'height must be a positive integer multiple of 16');
  requireCond(draft.bbox_coord_space === 'abs', 'Draft bbox_coord_space must be abs');
  requireCond(draft.bbox_format === 'xyxy', 'Draft bbox_format must be xyxy');

  const summary = draft.summary;
  checkFields(summary, SUMMARY_ALLOWED, SUMMARY_REQUIRED, 'summary');
  checkNonEmptyText(summary.caption, 'summary.caption');
  if ('canvas' in summary) {
    requireCond(
      CANVAS_TYPES.includes(summary.canvas),
      'summary.canvas must be single, multi_panel or collage'
    );
  }
  for (const key of ['meta', 'palette']) {
    if (key in summary) {
      checkStringArray(summary[key], `summary.${key}`);
    }
  }

  const items = draft.items;
  requireCond(Array.isArray(items) && items.length > 0, 'items must be a nonempty flat array');

  const compiledItems = items.map((item, index) => {
    const location = `items[${index}]`;
    checkFields(item, ITEM_ALLOWED, ITEM_REQUIRED, location);
    requireCond(
      ITEM_LABELS.includes(item.label),
      `${location}.label must be object, character or text`
    );
    checkNonEmptyText(item.caption, `${location}.caption`);
    if (item.label === 'text') {
      requireCond('text' in item, `${location}: text items require literal text`);
    }
    if ('text' in item) {
      checkNonEmptyText(item.text, `${location}.text`);
    }
    for (const key of ['tags', 'palette']) {
      if (key in item) {
        checkStringArray(item[key], `${location}.${key}`);
      }
    }

    const compiledItem = {};
    for (const [key, value] of Object.entries(item)) {
      compiledItem[key] = key === 'bbox' ? centeredBox(value, width, height, `${location}.bbox`) : value;
    }
    return compiledItem;
  });

  const result = {
    summary,
    items: compiledItems,
    bbox_coord_space: 'abs_centralized',
    bbox_format: 'yxyx',
  };
  return JSON.stringify(result);
}

export function validateDesignForCompile(design) {
  const d = normalizeDesign(design);
  const errors = [];

  if (!isPositiveInt16(d.width) || !isPositiveInt16(d.height)) {
    errors.push({
      message: '画布宽高必须是 16 的正整数倍',
      field: 'canvas',
      itemId: null,
    });
  }

  if (!d.summary.caption.trim()) {
    errors.push({
      message: '请填写右侧的全局提示词 (summary.caption)',
      field: 'summary.caption',
      itemId: null,
    });
  }

  if (d.items.length === 0) {
    errors.push({
      message: '请至少在左侧画布拉取一个区域框',
      field: 'items',
      itemId: null,
    });
  }

  d.items.forEach((item, index) => {
    const idxLabel = `#${index + 1}`;
    if (!item.caption.trim()) {
      errors.push({
        message: `区域 ${idxLabel} 缺少描述提示词 (caption)`,
        field: 'item.caption',
        itemId: item.id,
      });
    }
    if (item.label === 'text' && !item.text.trim()) {
      errors.push({
        message: `文字区域 ${idxLabel} 缺少需要渲染的文字内容 (text)`,
        field: 'item.text',
        itemId: item.id,
      });
    }
    try {
      centeredBox(item.bbox, d.width, d.height, `items[${index}].bbox`);
    } catch (err) {
      errors.push({
        message: `区域 ${idxLabel} 坐标无效：${err.message}`,
        field: 'item.bbox',
        itemId: item.id,
      });
    }
  });

  const draft = buildDraftJson(d);
  if (errors.length > 0) {
    return { ok: false, compiled: '', draft, errors };
  }

  try {
    const compiled = compileLayoutDraft(draft);
    return { ok: true, compiled, draft, errors: [] };
  } catch (err) {
    errors.push({
      message: err.message || '编译 Layout JSON 失败',
      field: 'compile',
      itemId: null,
    });
    return { ok: false, compiled: '', draft, errors };
  }
}

export function inspectImportJson(rawText) {
  if (typeof rawText !== 'string' || !rawText.trim()) {
    return { valid: false, kind: 'invalid', error: '请输入或粘贴 JSON 内容' };
  }

  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    return { valid: false, kind: 'invalid', error: `JSON 语法错误：${err.message}` };
  }

  if (!isPlainObject(parsed)) {
    return { valid: false, kind: 'invalid', error: 'JSON 根节点必须是对象 {...}' };
  }

  const space = parsed.bbox_coord_space;
  const fmt = parsed.bbox_format;

  if (space === 'abs' && fmt === 'xyxy') {
    if (!isPositiveInt16(parsed.width) || !isPositiveInt16(parsed.height)) {
      return { valid: false, kind: 'invalid', error: '草稿 JSON 的 width/height 必须是 16 的正整数倍' };
    }
    if (!isPlainObject(parsed.summary) || typeof parsed.summary.caption !== 'string') {
      return { valid: false, kind: 'invalid', error: '草稿 JSON 缺少 summary.caption' };
    }
    if (!Array.isArray(parsed.items)) {
      return { valid: false, kind: 'invalid', error: '草稿 JSON 缺少 items 数组' };
    }
    return {
      valid: true,
      kind: 'draft',
      width: parsed.width,
      height: parsed.height,
      itemCount: parsed.items.length,
      parsed,
    };
  }

  if (space === 'abs_centralized' && fmt === 'yxyx') {
    if (!isPlainObject(parsed.summary) || typeof parsed.summary.caption !== 'string') {
      return { valid: false, kind: 'invalid', error: '编译后 JSON 缺少 summary.caption' };
    }
    if (!Array.isArray(parsed.items) || parsed.items.length === 0) {
      return { valid: false, kind: 'invalid', error: '编译后 JSON 的 items 不能为空' };
    }

    let maxAbsX = 256;
    let maxAbsY = 256;
    for (let i = 0; i < parsed.items.length; i++) {
      const it = parsed.items[i];
      if (!isPlainObject(it) || !Array.isArray(it.bbox) || it.bbox.length !== 4 || !it.bbox.every(isFiniteNumber)) {
        return { valid: false, kind: 'invalid', error: `items[${i}].bbox 必须是 4 个有限数字 [y1,x1,y2,x2]` };
      }
      const [y1, x1, y2, x2] = it.bbox;
      if (y1 >= y2 || x1 >= x2) {
        return { valid: false, kind: 'invalid', error: `items[${i}].bbox 宽高必须大于 0` };
      }
      maxAbsY = Math.max(maxAbsY, Math.abs(y1), Math.abs(y2));
      maxAbsX = Math.max(maxAbsX, Math.abs(x1), Math.abs(x2));
    }

    const minWidth = alignCanvas32(Math.max(512, Math.ceil(maxAbsX * 2)));
    const minHeight = alignCanvas32(Math.max(512, Math.ceil(maxAbsY * 2)));
    return {
      valid: true,
      kind: 'compiled',
      minWidth,
      minHeight,
      suggestedWidth: Math.max(1024, minWidth),
      suggestedHeight: Math.max(1024, minHeight),
      itemCount: parsed.items.length,
      parsed,
    };
  }

  return {
    valid: false,
    kind: 'invalid',
    error: '未识别的格式：需要 MOSS-Image Draft (abs + xyxy) 或 Compiled (abs_centralized + yxyx) JSON',
  };
}

export function parseImportedLayoutJson(rawText, { name, width, height } = {}) {
  const info = inspectImportJson(rawText);
  if (!info.valid) {
    throw new Error(info.error);
  }

  const parsed = info.parsed;
  const now = new Date().toISOString();

  if (info.kind === 'draft') {
    const w = parsed.width;
    const h = parsed.height;
    const items = parsed.items.map((it, idx) => {
      if (!isPlainObject(it) || !Array.isArray(it.bbox) || it.bbox.length !== 4 || !it.bbox.every(isFiniteNumber)) {
        throw new Error(`items[${idx}].bbox 格式无效`);
      }
      const [x1, y1, x2, y2] = it.bbox;
      if (x1 < 0 || y1 < 0 || x2 > w || y2 > h || x1 >= x2 || y1 >= y2) {
        throw new Error(`items[${idx}].bbox 超出 ${w}×${h} 画布范围`);
      }
      return {
        id: generateItemId(),
        label: ITEM_LABELS.includes(it.label) ? it.label : 'object',
        caption: typeof it.caption === 'string' ? it.caption : '',
        text: typeof it.text === 'string' ? it.text : '',
        tags: cleanStringList(it.tags),
        palette: cleanStringList(it.palette),
        bbox: [x1, y1, x2, y2],
      };
    });

    return normalizeDesign({
      id: generateDesignId(),
      name: (name && name.trim()) || '导入的布局设计',
      width: w,
      height: h,
      summary: {
        caption: parsed.summary.caption || '',
        canvas: CANVAS_TYPES.includes(parsed.summary.canvas) ? parsed.summary.canvas : 'single',
        meta: cleanStringList(parsed.summary.meta),
        palette: cleanStringList(parsed.summary.palette),
      },
      items,
      created_at: now,
      updated_at: now,
    });
  }

  // Compiled format (abs_centralized + yxyx)
  const w = Number(width) || info.suggestedWidth;
  const h = Number(height) || info.suggestedHeight;
  if (!isPositiveInt16(w) || !isPositiveInt16(h)) {
    throw new Error('画布宽高必须是 16 的正整数倍');
  }
  const halfW = Math.trunc(w / 2);
  const halfH = Math.trunc(h / 2);

  const items = parsed.items.map((it, idx) => {
    const [y1c, x1c, y2c, x2c] = it.bbox;
    const x1 = x1c + halfW;
    const y1 = y1c + halfH;
    const x2 = x2c + halfW;
    const y2 = y2c + halfH;
    if (x1 < 0 || y1 < 0 || x2 > w || y2 > h || x1 >= x2 || y1 >= y2) {
      throw new Error(
        `items[${idx}].bbox [${x1},${y1},${x2},${y2}] 超出 ${w}×${h} 画布范围，请调大画布尺寸（至少 ${info.minWidth}×${info.minHeight}）`
      );
    }
    return {
      id: generateItemId(),
      label: ITEM_LABELS.includes(it.label) ? it.label : 'object',
      caption: typeof it.caption === 'string' ? it.caption : '',
      text: typeof it.text === 'string' ? it.text : '',
      tags: cleanStringList(it.tags),
      palette: cleanStringList(it.palette),
      bbox: [x1, y1, x2, y2],
    };
  });

  return normalizeDesign({
    id: generateDesignId(),
    name: (name && name.trim()) || '导入的布局设计',
    width: w,
    height: h,
    summary: {
      caption: parsed.summary.caption || '',
      canvas: CANVAS_TYPES.includes(parsed.summary.canvas) ? parsed.summary.canvas : 'single',
      meta: cleanStringList(parsed.summary.meta),
      palette: cleanStringList(parsed.summary.palette),
    },
    items,
    created_at: now,
    updated_at: now,
  });
}
