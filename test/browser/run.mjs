// node --experimental-websocket run.mjs: runs build/ (build.jl) in headless Chromium on the GPU; prints the
// report, and exits with 1 if a case failed.
import { openPage } from './cdp.mjs';

const FLAGS = ['--headless=new', '--use-angle=vulkan', '--enable-features=Vulkan', '--enable-unsafe-webgpu'];
const s = await openPage({ root: new URL('build', import.meta.url).pathname, flags: FLAGS });
let report;
try {
  report = await s.eval('window.run()');
} finally {
  await s.close();
}
console.log(JSON.stringify(report, null, 1));
if (s.logs.length) console.log(s.logs.join('\n'));
process.exit(report.ok ? 0 : 1);
