// Turn an ONNX file into a small skeleton that points at the weights inside the original bytes.
// The weights can then go straight to the graphics chip, without a second and third copy in memory.
export function splitOnnx(u, name = 'weights', min = 1024) {
  const rd = o => { let r = 0, m = 1, b; do { b = u[o++]; r += (b & 127) * m; m *= 128; } while (b & 128); return [r, o]; };
  const vi = v => { const a = []; do { const b = v % 128; v = Math.floor(v / 128); a.push(v ? b | 128 : b); } while (v); return Uint8Array.from(a); };
  const enc = new TextEncoder();
  const cat = p => { let n = 0; for (const x of p) n += x.length; const r = new Uint8Array(n); n = 0; for (const x of p) { r.set(x, n); n += x.length; } return r; };
  const field = (no, body) => cat([vi(no * 8 + 2), vi(body.length), body]);
  function* fields(s, e) { // [number, start of the whole field, start of its content, end]
    let o = s;
    while (o < e) {
      const f = o; let key; [key, o] = rd(o);
      const wire = key % 8, no = Math.floor(key / 8); let c = o;
      if (wire === 0) [, o] = rd(o); else if (wire === 1) o += 8; else if (wire === 5) o += 4;
      else if (wire === 2) { let n; [n, o] = rd(o); c = o; o += n; } else throw new Error('unknown model format');
      yield [no, f, c, o];
    }
  }
  const tensor = (s, e) => {
    const keep = []; let raw = null;
    for (const [no, f, c, end] of fields(s, e)) if (no === 9) raw = [c, end - c]; else keep.push(u.subarray(f, end));
    if (!raw || raw[1] < min) return null; // small ones (shapes and so on) stay inside
    const kv = (k, v) => field(13, cat([field(1, enc.encode(k)), field(2, enc.encode(v))]));
    return cat([...keep, kv('location', name), kv('offset', String(raw[0])), kv('length', String(raw[1])), Uint8Array.from([14 * 8, 1])]);
  };
  const model = [];
  for (const [no, f, c, e] of fields(0, u.length)) {
    if (no !== 7) { model.push(u.subarray(f, e)); continue; }
    const graph = [];
    for (const [n2, f2, c2, e2] of fields(c, e)) { const t = n2 === 5 ? tensor(c2, e2) : null; graph.push(t ? field(5, t) : u.subarray(f2, e2)); }
    model.push(field(7, cat(graph)));
  }
  return cat(model);
}
