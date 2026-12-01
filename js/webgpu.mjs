// The browser side of WebGPU.JSExecutor (src/host/js.jl): the imports `webgpu.*` of a Julia program
// compiled to WebAssembly by WasmCodegen with `Config(import_libraries = ["webgpu"])`. With
// WasmCodegen's js/julia.mjs:
//
//   const { instance } = await instantiate(bytes, { imports: (host) => ({ webgpu: webgpuImports(host) }) });
//   const run = WebAssembly.promising(instance.exports.run);   // every export that uses an executor
//
// The imports are called by the C ABI: an array as the address of its bytes in the module's memory
// (`host.bytes`) and their length, which are BigInts, like every 64-bit integer.
//
// `create`, `init_heap`, `create_pipeline` and `heap_read` wait for the GPU, suspending the module
// (JSPI), and collect the errors of the WebGPU calls made since the previous of them: each call is
// in error scopes, and errors outside them (uncaptured) and a lost device are recorded too. Julia
// asks for them (`error_length`, `error_message`) after each of these calls.

const SCOPES = ['validation', 'out-of-memory', 'internal'];

export function webgpuImports(host) {
  const executors = new Map(), utf8 = new TextEncoder();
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
  // the errors since the last `error_message`, or that the device is lost
  function message(ex) {
    return utf8.encode(ex.lost !== null ? `device lost: ${ex.lost}` : ex.errors.join('\n'));
  }
  function submit(ex, encode) {
    const encoder = ex.device.createCommandEncoder();
    encode(encoder);
    ex.device.queue.submit([encoder.finish()]);
  }

  return {
    // a high-performance hardware adapter's device, with the default limits
    create: new WebAssembly.Suspending(async () => {
      const ex = { device: null, errors: [], pending: [], lost: null, pipelines: [] };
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
    create_pipeline: new WebAssembly.Suspending(async (id, position, length) => {
      const ex = executors.get(id), d = ex.device;
      const code = host.string(position, length);
      ex.pipelines.push(scoped(ex, () => d.createComputePipeline({ layout: ex.pipelineLayout,
        compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } })));
      await settle(ex);
      return ex.pipelines.length;
    }),

    heap_write: (id, heapOffset, position, length) => {
      const ex = executors.get(id);
      scoped(ex, () => ex.device.queue.writeBuffer(ex.heap, Number(heapOffset), host.bytes(position, length)));
    },

    dispatch: (id, pipeline, position, length, x, y, z) => {
      const ex = executors.get(id);
      scoped(ex, () => {
        ex.device.queue.writeBuffer(ex.args, 0, host.bytes(position, length));
        submit(ex, (encoder) => {
          const pass = encoder.beginComputePass();
          pass.setPipeline(ex.pipelines[pipeline - 1]);
          pass.setBindGroup(0, ex.bindGroup);
          pass.dispatchWorkgroups(x >>> 0, y >>> 0, z >>> 0);
          pass.end();
        });
      });
    },

    // after all submitted work: heap bytes from `heapOffset` into the `length` bytes at `position`,
    // and the error flag (word 0), the result; both copied by one submit into one buffer, mapped once
    heap_read: new WebAssembly.Suspending(async (id, heapOffset, position, length) => {
      const ex = executors.get(id), d = ex.device, n = Number(length);
      const staging = scoped(ex, () => d.createBuffer({ size: 4 + n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      scoped(ex, () => submit(ex, (encoder) => {
        encoder.copyBufferToBuffer(ex.heap, 0, staging, 0, 4);
        encoder.copyBufferToBuffer(ex.heap, Number(heapOffset), staging, 4, n);
      }));
      let flag = 0;
      try {
        await staging.mapAsync(GPUMapMode.READ);
        const mapped = staging.getMappedRange();
        flag = new Uint32Array(mapped, 0, 1)[0];
        host.bytes(position, length).set(new Uint8Array(mapped, 4, n));  // a view taken after the wait
      } catch (e) {
        ex.errors.push(`mapping the read-back buffer failed: ${e.message}`);
      } finally {
        staging.destroy();
      }
      await settle(ex);
      return flag;
    }),

    // the length in bytes of the message `error_message` gives, 0 if there is none
    error_length: (id) => BigInt(message(executors.get(id)).length),

    // the message, into the `length` bytes at `position`; the errors are cleared
    error_message: (id, position, length) => {
      const ex = executors.get(id);
      host.bytes(position, length).set(message(ex));
      ex.errors.length = 0;
    },
  };
}
