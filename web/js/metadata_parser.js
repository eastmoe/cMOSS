// Client-side PNG iTXt / tEXt `cmoss_meta` parser for drag-and-drop re-import

const PNG_SIG = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

export async function parsePngCmossMeta(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  if (buf.length < 8) {
    throw new Error('文件过小，不是有效的 PNG 图像');
  }
  for (let i = 0; i < 8; i++) {
    if (buf[i] !== PNG_SIG[i]) {
      throw new Error('不支持的文件格式，请拖入 PNG 图像');
    }
  }

  const view = new DataView(buf.buffer);
  const decoder = new TextDecoder('utf-8');
  let pos = 8;

  while (pos + 12 <= buf.length) {
    const len = view.getUint32(pos, false);
    const type = String.fromCharCode(buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]);
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > buf.length) break;

    if (type === 'iTXt' || type === 'tEXt') {
      const chunk = buf.subarray(dataStart, dataEnd);
      const nulIdx = chunk.indexOf(0);
      if (nulIdx > 0) {
        const keyword = decoder.decode(chunk.subarray(0, nulIdx));
        if (keyword === 'cmoss_meta') {
          if (type === 'tEXt') {
            return JSON.parse(decoder.decode(chunk.subarray(nulIdx + 1)));
          }
          // iTXt: keyword \0 comp_flag(1) comp_method(1) lang\0 translated\0 text
          const compFlag = chunk[nulIdx + 1];
          if (compFlag !== 0) {
            throw new Error('暂不支持压缩格式的 iTXt 元数据块');
          }
          let p = nulIdx + 3;
          while (p < chunk.length && chunk[p] !== 0) p++;
          p++; // skip lang NUL
          while (p < chunk.length && chunk[p] !== 0) p++;
          p++; // skip translated keyword NUL
          return JSON.parse(decoder.decode(chunk.subarray(p)));
        }
      }
    } else if (type === 'IEND') {
      break;
    }

    pos = dataEnd + 4;
  }

  throw new Error('该 PNG 中未包含 cMOSS 元数据 (cmoss_meta)');
}

export function basenameOf(pathStr) {
  if (!pathStr) return '';
  const parts = String(pathStr).split(/[/\\]/);
  return parts[parts.length - 1] || '';
}
