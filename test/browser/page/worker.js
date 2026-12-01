// Runs app.wasm (test/browser/app.jl) in the sequence build.jl ran it natively, compares each case's
// result with expected.json, and posts the report.
import { instantiate } from './julia.mjs';
import { webgpuImports } from './webgpu.mjs';

const hex = (b) => Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
const unhex = (s) => new Uint8Array(s.match(/../g)?.map((h) => parseInt(h, 16)) ?? []);
const int64s = (b) => Array.from(new BigInt64Array(b.buffer, 0, b.length / 8), Number);

// within 8 units in the last place of the expected value, NaNs and infinities exactly
function f32close(got, want) {
  const g = new Float32Array(got.buffer), w = new Float32Array(want.buffer);
  if (g.length !== w.length) return 'length differs';
  for (let i = 0; i < w.length; i++) {
    if (Object.is(g[i], w[i]) || (isNaN(g[i]) && isNaN(w[i]))) continue;
    const ulp = w[i] === 0 ? 1.4e-45 : 2 ** (Math.floor(Math.log2(Math.abs(w[i]))) - 23);
    if (!isFinite(w[i]) || Math.abs(g[i] - w[i]) > 8 * ulp) return `element ${i}: ${g[i]}, expected ${w[i]}`;
  }
  return null;
}
function exactly(got, want) {
  if (got.length !== want.length) return `${got.length} bytes, expected ${want.length}`;
  const i = got.findIndex((x, k) => x !== want[k]);
  return i < 0 ? null : `byte ${i}: ${got[i]}, expected ${want[i]}`;
}

async function main() {
  const report = { ok: true, cases: [], timings: {} };
  const fail = (what) => { report.ok = false; report.failures = [...(report.failures ?? []), what]; };
  const expected = await (await fetch('expected.json')).json();
  const { info } = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  report.adapter = { vendor: info.vendor, architecture: info.architecture, description: info.description,
                     isFallbackAdapter: info.isFallbackAdapter };
  if (info.isFallbackAdapter !== false) fail(`the adapter is not known to be a hardware one: ${info.isFallbackAdapter}`);
  let t = performance.now();
  let last;  // the bytes of the last result, which the module gives by `page.result`
  const { instance } = await instantiate(await fetch('app.wasm'), {
    imports: (host) => ({ webgpu: webgpuImports(host), page: { result: (p, n) => { last = host.bytes(p, n).slice(); } } }) });
  report.timings.instantiate_ms = performance.now() - t;
  const raw = instance.exports;
  const x = {};
  for (const [k, f] of Object.entries(raw)) if (typeof f === 'function') x[k] = WebAssembly.promising(f);
  const timed = async (f, ...args) => { const t0 = performance.now(); const r = await f(...args); return [r, performance.now() - t0]; };
  // the bytes `f(...args)` gives, and its time
  const given = async (f, ...args) => {
    last = undefined;
    const [, ms] = await timed(f, ...args);
    if (last === undefined) throw new Error(`${f.name} gave no result`);
    return [last, ms];
  };

  [report.free_bytes, report.timings.start_ms] = await timed(x.start, BigInt(expected.heap_size));
  report.free_bytes = Number(report.free_bytes);
  for (const [p, pass] of expected.passes.entries()) {
    for (const c of pass) {
      const [got, ms] = await given(x[c.name]);
      const want = unhex(c.hex);
      const entry = { pass: p + 1, name: c.name, ms, bytes: got.length };
      if (c.compare === 'message') {
        entry.message = new TextDecoder().decode(got);
        entry.native_message = new TextDecoder().decode(want);
        if (got.length === 0) fail(`${c.name}: no message`);
      } else {
        const problem = c.compare === 'f32' ? f32close(got, want) : exactly(got, want);
        if (problem) fail(`pass ${p + 1}, ${c.name}: ${problem}`);
        if (c.compare === 'f32') entry.bit_exact = exactly(got, want) === null;
        entry.result = c.name === 'pipelines' || c.name === 'errors' ? int64s(got.slice(0, 8 * Math.min(10, got.length / 8))) : undefined;
      }
      report.cases.push(entry);
    }
  }
  report.timings.pipeline_bench_ns = int64s((await given(x.pipeline_bench))[0]);
  report.timings.native_pipeline_bench_ns = expected.native_pipeline_bench;
  report.timings.bench = [];
  for (const [k, n] of expected.bench_sizes.entries()) {
    const [got, ms] = await given(x.bench, BigInt(n));
    const ns = int64s(got);
    if (ns[3] !== 1) fail(`bench ${n}: the arrays differ`);
    report.timings.bench.push({ n, call_ms: ms, ns, native_ns: expected.native_bench[k] });
  }
  const closed = await x.finish();
  if (closed !== 1n) fail(`finish: ${closed}, expected 1 (an ArgumentError after close)`);
  return report;
}

main().then(postMessage, (e) => postMessage({ ok: false, error: `${e}\n${e.stack ?? ''}` }));
