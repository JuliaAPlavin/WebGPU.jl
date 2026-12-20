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
compiled when it is, in its world. A generated function, recompiled after a method it calls is
redefined.
"""
function kernel_info end

"""
    WebGPU.result_eltype(::Type{F}, ::Type{Tuple{Xs...}}) -> Type

The type that `f::F` returns for arguments of the types `Xs` on the device: inferred with the
device's methods, so also for functions that read device arrays. A constant of the calling code,
like [`kernel_info`](@ref).
"""
function result_eltype end

"""
    WebGPU.glsl(fs::NamedTuple, D::Type, X::Type) -> String

GLSL functions with the names of `fs`, where `name(x)` computes `fs.name(data::D, x::X)`: the same
text for `#version 410 core` and `#version 300 es`.

- `X` and the result of each function consist of 1 to 4 Float32s: `float`, `vec2`, `vec3` or `vec4`.
- The primitive fields of `D`, which are Float32, Int32, UInt32 or Bool, are read from the uniforms
  `jl_u1`, `jl_u2`, ...: [`uniforms`](@ref) gives their values. A [`Texture`](@ref) in `D` reads a
  sampler. The program declares the uniforms and the samplers before this text, and for
  `#version 300 es` the default precision `highp` of `float`, `int` and its samplers.
- The functions capture nothing. GLSL cannot report exceptions, so code that may throw one is
  an error, as is 64-bit integer arithmetic.

A constant of the calling code, like [`kernel_info`](@ref).
"""
function glsl end
