# WebGPU.jl

`map` over GPU arrays through WebGPU, in a Julia process and in the browser. The function
mapped is compiled to a WGSL compute shader (Julia → LLVM IR by GPUCompiler → WGSL), and run:

- natively, by [wgpu-native](https://github.com/gfx-rs/wgpu-native) (`NativeExecutor`);
- in the browser, by the browser's WebGPU (`JSExecutor`), for a program compiled to
  WebAssembly by [WasmCodegen.jl](https://github.com/gbaraldi/WasmCodegen.jl).

The same code runs on both: data moves with [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl), as
on the other GPU back-ends, and only the creation of the device differs.

## Example

```julia
using WebGPU, Adapt

# the same code for the CPU (`to = Array`) and the GPU (`to =` a `WebGPU.Device`)
function compute(to, n)
    x = adapt(to, Float32.(1:n))     # to the device
    y = map(v -> 2v^2 + 1, x)        # on the device: compiled to WGSL
    return adapt(Array, y)           # back
end
```

### In Julia

```julia
dev = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 2^24)   # 16 MiB for the arrays
compute(dev, 1000)[1:3]       # Float32[3.0, 9.0, 19.0]
compute(Array, 1000)[1:3]     # the same, on the CPU
close(dev)
```

### In the browser

The Julia program, compiled to WebAssembly with the WGSL of its kernels:

```julia
using WasmCodegen

function run(n::Int64)
    dev = WebGPU.Device(WebGPU.JSExecutor; heap_size = 2^24)
    r = compute(dev, n)
    close(dev)
    return r[end]
end

c = WasmCodegen.compile(run, (Int64,); config = WasmCodegen.Config(import_libraries = ["webgpu"]))
mkpath("site")
write("site/app.wasm", c.bytes)
cp(WasmCodegen.JS_HOST, "site/julia.mjs"; force = true)
cp(joinpath(pkgdir(WebGPU), "js", "webgpu.mjs"), "site/webgpu.mjs"; force = true)
```

and the page, `site/index.html`, which shows `2000001`:

```html
<!doctype html>
<script type="module">
import { instantiate } from './julia.mjs';
import { webgpuImports } from './webgpu.mjs';

const { instance } = await instantiate(await fetch('app.wasm'),
  { imports: (host) => ({ webgpu: webgpuImports(host) }) });
const run = WebAssembly.promising(instance.exports.run);   // it waits for the GPU
document.body.textContent = await run(1000n);
</script>
```

`Config(import_libraries = ["webgpu"])` makes the `JSExecutor`'s calls imports of the module,
which `js/webgpu.mjs` provides. Every export that uses a device waits for the GPU, so it is
called through `WebAssembly.promising` (JSPI): the browser needs WebGPU and JSPI, as recent
Chromium has. The revisions of WasmCodegen.jl this is tested with are those of
`test/browser/Project.toml`.

## What runs on the device

- Element types of device arrays: isbits types whose primitive fields have 4 or 8 bytes:
  `Float32`, `Int32`, `UInt32`, `Int64`, `UInt64`, and structs and tuples of them. `Float64`,
  `Bool`, `Int8`, `Int16` and unions are not supported.
- The mapped function may capture scalars, structs, tuples and device arrays, and read and
  write the captured arrays.
- `Float32` math is WGSL's builtins where WGSL has one, with their accuracy.
- An exception thrown in a kernel surfaces at the next read (`Array(x)`, `adapt(Array, x)`) as a
  `WebGPU.KernelError`; the device stays usable.
- Kernels are compiled once per Julia session: after redefining a function that a kernel calls,
  restart Julia.
- Device memory is released by `WebGPU.free(x)`, or with the whole device by `close(dev)`.
- Natively, wgpu-native is downloaded on first use; Linux x86_64 only for now.
- Natively, `rem` of negative `Int8`–`Int32` can be wrong on NVIDIA and OpenGL: a wgpu bug, fixed
  upstream ([#9674](https://github.com/gfx-rs/wgpu/pull/9674), [#9687](https://github.com/gfx-rs/wgpu/pull/9687)).
