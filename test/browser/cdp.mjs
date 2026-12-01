// Headless Chromium over CDP, with a static server of `root`; dependency-free.
// openPage({ root, page, flags, profile, stderrLog }) -> { eval, logs, close }, once the page sets `window.pageReady`.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, readFile, createWriteStream } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, extname, resolve } from 'node:path';
import http from 'node:http';

const TYPES = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm',
  '.json': 'application/json', '.wgsl': 'text/plain' };

export function serve(root) {
  const server = http.createServer((req, res) => {
    const file = join(root, decodeURIComponent(req.url.split('?')[0]));
    readFile(file, (err, data) => {
      if (err) { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
      res.end(data);
    });
  });
  return new Promise(r => server.listen(0, '127.0.0.1', () => r(server)));
}

function rpc(ws) {
  let id = 0; const pending = new Map(); const handlers = [];
  ws.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.id !== undefined && pending.has(m.id)) {
      const { res, rej } = pending.get(m.id); pending.delete(m.id);
      (m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result));
    } else handlers.forEach(h => h(m));
  };
  return {
    send: (method, params = {}, extra = {}) => new Promise((res, rej) => {
      const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params, ...extra }));
    }),
    on: h => handlers.push(h),
  };
}

export const CHROME = process.env.CHROME ?? '/usr/bin/chromium-browser';

export async function openPage({ root, page = 'index.html', flags = [], profile, stderrLog, env }) {
  const server = await serve(resolve(root));
  const url = `http://127.0.0.1:${server.address().port}/${page}`;
  const ownProfile = profile === undefined;
  profile ??= mkdtempSync(join(tmpdir(), 'browserexp-prof-'));
  const logs = [];
  const args = [...flags, '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
    '--password-store=basic',   // not the desktop keyring, which a page load would wait for
    '--disable-background-timer-throttling', '--disable-renderer-backgrounding', 'about:blank'];
  const proc = spawn(CHROME, args, { stdio: ['ignore', 'pipe', 'pipe'], env: env ?? process.env });
  const errOut = stderrLog ? createWriteStream(stderrLog, { flags: 'a' }) : null;
  errOut?.write(`### ${new Date().toISOString()} ${CHROME} ${args.join(' ')}\n`);
  const wsurl = await new Promise((res, rej) => {
    let buf = '';
    const onData = d => { buf += d; errOut?.write(d); const m = buf.match(/DevTools listening on (ws:\S+)/); if (m) res(m[1]); };
    proc.stdout.on('data', onData); proc.stderr.on('data', onData);
    proc.once('exit', c => rej(new Error(`chromium exited ${c}: ${buf.slice(-3000)}`)));
  });
  proc.stdout.on('data', d => errOut?.write(d)); proc.stderr.on('data', d => errOut?.write(d));
  const ws = new WebSocket(wsurl); await new Promise(r => ws.onopen = r);
  const c = rpc(ws);
  c.on(m => {
    if (m.method === 'Runtime.consoleAPICalled') logs.push(`[${m.params.type}] ` + m.params.args.map(a => a.value ?? a.description).join(' '));
    else if (m.method === 'Runtime.exceptionThrown') logs.push('[exception] ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
    else if (m.method === 'Log.entryAdded') logs.push(`[log ${m.params.entry.level}] ${m.params.entry.text}`);
  });
  const { targetId } = await c.send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await c.send('Target.attachToTarget', { targetId, flatten: true });
  const t = (method, params) => c.send(method, params, { sessionId });
  await t('Runtime.enable'); await t('Page.enable'); await t('Log.enable');
  const s = {
    logs, url, profile,
    async eval(expression) {
      const r = await t('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
      if (r.exceptionDetails) throw new Error('page: ' + (r.exceptionDetails.exception?.description ?? r.exceptionDetails.text));
      return r.result.value;
    },
    async goto(u) { await t('Page.navigate', { url: u }); },
    async navigate(p) { await t('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/${p}` }); },
    async waitFor(expr, ms = 120000) {
      const t0 = Date.now();
      for (;;) {
        const v = await s.eval(expr).catch(() => undefined);
        if (v) return v;
        if (Date.now() - t0 > ms) throw new Error(`timeout waiting for ${expr}\n` + logs.slice(-20).join('\n'));
        await new Promise(r => setTimeout(r, 50));
      }
    },
    async close() {
      ws.close();
      const exited = new Promise(r => proc.once('close', r));
      proc.kill();
      await exited;
      server.close();
      errOut?.end();
      if (ownProfile) rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    },
  };
  await t('Page.navigate', { url });
  await s.waitFor('window.pageReady === true');
  return s;
}
