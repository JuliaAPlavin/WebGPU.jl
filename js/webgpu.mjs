// The browser side of WebGPU.JSExecutor (src/host/js.jl): the imports `webgpu.*` of a Julia program
// compiled to WebAssembly by WasmCodegen with `Config(import_libraries = ["webgpu"])`. With
// WasmCodegen's js/julia.mjs:
//
//   const { instance } = await instantiate(bytes, { imports: (host) => ({ webgpu: webgpuImports(host) }) });
//   const run = WebAssembly.promising(instance.exports.run);   // every export that uses an executor
//
// `create`, `init_heap`, `create_pipeline` and `heap_read` wait for the GPU, suspending the module
// (JSPI), and collect the errors of the WebGPU calls made since the previous of them: each call is
// in error scopes, and errors outside them (uncaptured) and a lost device are recorded too. Julia
// asks for them (`error_message`) after each of these calls. Bytes for Julia (a read, a message)
// wait in the executor's outbox, which Julia pulls 8 bytes at a time.

const SCOPES = ['validation', 'out-of-memory', 'internal'];

export function webgpuImports(host) {
  const executors = new Map();
  let lastId = 0;

  // `op()` in error scopes, which the next `settle` collects
  function scoped(ex, op) {
    for (const s of SCOPES) ex.device.pushErrorScope(s);
    try {
      return op();
    } finally {
      for (const _ of SCOPES) ex.pending.push(ex.device.popErrorScope().catch((e) => e));
    }
  }
  async function settle(ex) {
    for (const e of await Promise.all(ex.pending.splice(0))) if (e) ex.errors.push(e.message);
  }
  function setOutbox(ex, bytes) {
    const padded = new Uint8Array(Math.ceil(bytes.length / 8) * 8);
    padded.set(bytes);
    ex.outbox = new DataView(padded.buffer);
  }
  function submit(ex, encode) {
    const encoder = ex.device.createCommandEncoder();
    encode(encoder);
    ex.device.queue.submit([encoder.finish()]);
  }

  return {
    // a high-performance hardware adapter's device, with the default limits
    create: new WebAssembly.Suspending(async () => {
      const ex = { device: null, errors: [], pending: [], lost: null, outbox: null, pipelines: [] };
      executors.set(++lastId, ex);
      try {
        if (!navigator.gpu) throw new Error('this browser has no WebGPU');
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) throw new Error('no adapter is available');
        if (adapter.info.isFallbackAdapter)
          throw new Error(`only a software (fallback) adapter is available: ${adapter.info.description || adapter.info.vendor}`);
        ex.device = await adapter.requestDevice();
      } catch (e) {
        ex.errors.push(`requesting a device failed: ${e.message}`);
        return lastId;
      }
      ex.device.lost.then((info) => { ex.lost = `(reason ${info.reason}) ${info.message}`; });
      ex.device.addEventListener('uncapturederror', (e) => ex.errors.push(e.error.message));
      return lastId;
    }),

    max_heap_size: (id) => {
      const { limits } = executors.get(id).device;
      return BigInt(Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize));
    },

    // the zero-initialised heap and argument buffers, and the bind group of every pipeline
    init_heap: new WebAssembly.Suspending(async (id, heapSize, argsCapacity) => {
      const ex = executors.get(id), d = ex.device;
      scoped(ex, () => {
        ex.heap = d.createBuffer({ size: Number(heapSize),
                                   usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        ex.args = d.createBuffer({ size: Number(argsCapacity), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const layout = d.createBindGroupLayout({ entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
        ex.pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
        ex.bindGroup = d.createBindGroup({ layout, entries: [
          { binding: 0, resource: { buffer: ex.args } }, { binding: 1, resource: { buffer: ex.heap } }] });
      });
      await settle(ex);
    }),

    close: (id) => {
      executors.get(id).device?.destroy();
      executors.delete(id);
    },

    // a pipeline's number, from 1
    create_pipeline: new WebAssembly.Suspending(async (id, offset, length) => {
      const ex = executors.get(id), d = ex.device;
      const code = host.string(offset, length);
      ex.pipelines.push(scoped(ex, () => d.createComputePipeline({ layout: ex.pipelineLayout,
        compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } })));
      await settle(ex);
      return ex.pipelines.length;
    }),

    heap_write: (id, heapOffset, offset, length) => {
      const ex = executors.get(id);
      scoped(ex, () => ex.device.queue.writeBuffer(ex.heap, Number(heapOffset), host.bytes(offset, length)));
    },

    dispatch: (id, pipeline, offset, length, x, y, z) => {
      const ex = executors.get(id);
      scoped(ex, () => {
        ex.device.queue.writeBuffer(ex.args, 0, host.bytes(offset, length));
        submit(ex, (encoder) => {
          const pass = encoder.beginComputePass();
          pass.setPipeline(ex.pipelines[pipeline - 1]);
          pass.setBindGroup(0, ex.bindGroup);
          pass.dispatchWorkgroups(x >>> 0, y >>> 0, z >>> 0);
          pass.end();
        });
      });
    },

    // after all submitted work: heap bytes `heapOffset .+ (0:length-1)` into the outbox
    heap_read: new WebAssembly.Suspending(async (id, heapOffset, length) => {
      const ex = executors.get(id), d = ex.device, n = Number(length);
      const staging = scoped(ex, () => d.createBuffer({ size: n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      scoped(ex, () => submit(ex, (encoder) => encoder.copyBufferToBuffer(ex.heap, Number(heapOffset), staging, 0, n)));
      try {
        await staging.mapAsync(GPUMapMode.READ);
        setOutbox(ex, new Uint8Array(staging.getMappedRange()));
      } catch (e) {
        ex.errors.push(`mapping the read-back buffer failed: ${e.message}`);
      } finally {
        staging.destroy();
      }
      await settle(ex);
    }),

    // the length in bytes of the errors since the last call, or that the device is lost, 0 if neither;
    // the message, if any, into the outbox
    error_message: (id) => {
      const ex = executors.get(id);
      const message = ex.lost !== null ? `device lost: ${ex.lost}` : ex.errors.splice(0).join('\n');
      const bytes = new TextEncoder().encode(message);
      if (bytes.length > 0) setOutbox(ex, bytes);
      return BigInt(bytes.length);
    },

    pull: (id, k) => executors.get(id).outbox.getBigUint64(Number(k) * 8, true),
  };
}
