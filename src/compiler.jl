"""
    WebGPU.wgsl(TT::Type{<:Tuple}; world = Base.tls_world_age()) -> String

The WGSL compute shader of [`map_kernel`](@ref) for the device-side argument types
`TT = Tuple{F, Out, Xs...}`, which computes `out[i] = f(xs[1][i], xs[2][i], ...)`, with the
methods of world `world`.

The shader's interface:
- `@group(0) @binding(0) var<storage, read> args: array<u32>`: the bytes of the argument tuple
  `(f, out, xs...)` in the host's layout;
- `@group(0) @binding(1) var<storage, read_write> heap: array<u32>`: the heap, which the device
  arrays point into (by byte offset), with the error flag in word 0: any exception thrown in a
  kernel sets it to 1, and what that invocation computes after it is unspecified;
- entry point `main`, `@workgroup_size(64)`, dispatched as a 2-D grid of workgroups covering
  `length(out)` invocations: invocation `(x, y)` of the grid computes element
  `x + y * 64 * num_workgroups.x + 1`.

Implemented by the extension `WebGPUCompilerExt`, which loading GPUCompiler, LLVM and GPUToolbox
enables.
"""
function wgsl end

"""
    WebGPU.wgsl_info(TT::Type{<:Tuple}; world = Base.tls_world_age())

Like [`wgsl`](@ref), with the LLVM IR the shader was printed from and statistics of the shader,
as a named tuple.
"""
function wgsl_info end

"""
    WebGPU.kernel_info(TT::Type{<:Tuple}) -> (wgsl, key)

[`wgsl`](@ref)`(TT)` and its hash, the key of its pipeline: constants of the calling code,
compiled when it is, in its world. A generated function, so a kernel is compiled once per
session: redefining a function it calls takes a restart of Julia.
"""
function kernel_info end

"""
    WebGPU.result_eltype(::Type{F}, ::Type{Tuple{Xs...}}) -> Type

The type that `f::F` returns for arguments of the types `Xs` on the device: inferred with the
device's methods, so also for functions that read device arrays. A constant of the calling code,
like [`kernel_info`](@ref).
"""
function result_eltype end

function register_compiler_hint()
    Base.Experimental.register_error_hint(MethodError) do io, exc, _, _
        exc.f in (wgsl, wgsl_info, kernel_info, result_eltype) && isempty(methods(exc.f)) &&
            print(io, "\nThe WGSL compiler is the extension WebGPUCompilerExt: load GPUCompiler, LLVM and GPUToolbox to enable it.")
    end
end
