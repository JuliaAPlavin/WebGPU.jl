# The WGSL module of a kernel.

using GPUCompiler: GPUCompiler
using LLVM: LLVM
using .Compiler: Compiler, Emitter, Unit, WGSL, ShaderError, typename, typenames, helpercode, emit_body,
                 compile_llvm, device_return_type, constant_code

# limits of WGSL
const MAX_NESTING = 127            # brace-enclosed statements in a function
const MAX_FUNCTION_VAR_BYTES = 8192

"""Size and alignment of the WGSL type of `t` (WGSL's memory layout rules)."""
function wgsllayout(E::Emitter{WGSL}, t::LLVM.LLVMType)
    if t isa LLVM.StructType
        size, align = 0, 1
        for el in LLVM.elements(t)
            s, a = wgsllayout(E, el)
            size = cld(size, a) * a + s
            align = max(align, a)
        end
        return (cld(size, align) * align, align)
    elseif t isa LLVM.ArrayType
        s, a = wgsllayout(E, LLVM.element_type(t))
        return (LLVM.array_length(t) * cld(s, a) * a, a)
    end
    n = typename(E, t) == typenames(E).u64 ? 8 : 4
    return (n, n)
end

Compiler.returnstatement(::Emitter{WGSL}) = "return;"

"""The WGSL module whose entry point is `fn`, and statistics of it."""
function emit_module(fn::LLVM.Function)
    body, E = emit_body(Unit{WGSL}(), fn)
    varbytes = E.stackbytes + sum(v -> wgsllayout(E, LLVM.value_type(v))[1], E.vars; init = 0)
    varbytes <= MAX_FUNCTION_VAR_BYTES || throw(ShaderError(WGSL,
        "the shader needs $varbytes bytes of function-scope variables, WGSL allows $MAX_FUNCTION_VAR_BYTES " *
        "($(E.stackbytes) bytes of them for stack memory, i.e. allocations that LLVM could not eliminate)", []))
    depth = E.maxdepth + 1
    depth <= MAX_NESTING || throw(ShaderError(WGSL,
        "the shader's statements are nested $depth deep, WGSL allows $MAX_NESTING", []))
    src = join([E.unit.structdecls; join(helpercode(E.unit), "\n");
                "@group(0) @binding(0) var<storage, read> args: array<u32>;";
                "@group(0) @binding(1) var<storage, read_write> heap: array<u32>;";
                "@compute @workgroup_size($(WORKGROUP_SIZE))";
                "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {";
                body * "}\n"], "\n")
    stats = (; bytes = sizeof(src), blocks = length(LLVM.blocks(fn)), depth, varbytes, vars = length(E.vars),
             lets = length(E.names) - length(E.vars), stackbytes = E.stackbytes)
    return src, stats
end

"""
    WebGPU.wgsl_info(TT::Type{<:Tuple}; world = Base.tls_world_age())

Like [`wgsl`](@ref), with the LLVM IR the shader was printed from and statistics of the shader,
as a named tuple.
"""
function wgsl_info(@nospecialize(TT::Type{<:Tuple}); world::UInt = Base.tls_world_age())
    check_argument_types(TT)
    GPUCompiler.JuliaContext() do _
        mod, fn = compile_llvm(GPUCompiler.methodinstance(typeof(entry), Tuple{Type{TT}}, world), world)
        llvm = string(mod)
        src, stats = emit_module(fn)
        (; wgsl = src, llvm, stats...)
    end
end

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
wgsl(@nospecialize(TT::Type{<:Tuple}); world::UInt = Base.tls_world_age()) = wgsl_info(TT; world).wgsl

"""
    WebGPU.kernel_info(TT::Type{<:Tuple}) -> (wgsl, key)

[`wgsl`](@ref)`(TT)` and its hash, the key of its pipeline: constants of the calling code,
compiled when it is, in its world. A generated function, recompiled after a method it calls is
redefined.
"""
function kernel_info end

function kernel_info_generator(world::UInt, source, self, TT)
    @nospecialize
    T = TT.parameters[1]
    src = wgsl(T; world)
    constant_code(world, source, :kernel_info, (:TT,), (src, hash(src)),
                  GPUCompiler.methodinstance(typeof(entry), Tuple{Type{T}}, world))
end
@eval function kernel_info(TT)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, kernel_info_generator))
end

"""
    WebGPU.result_eltype(::Type{F}, ::Type{Tuple{Xs...}}) -> Type

The type that `f::F` returns for arguments of the types `Xs` on the device: inferred with the
device's methods, so also for functions that read device arrays. A constant of the calling code,
like [`kernel_info`](@ref).
"""
function result_eltype end

function result_eltype_generator(world::UInt, source, self, F, Xs)
    @nospecialize
    T = device_return_type(F.parameters[1], Xs.parameters[1], world)
    constant_code(world, source, :result_eltype, (:F, :Xs), T,
                  GPUCompiler.methodinstance(F.parameters[1], Xs.parameters[1], world))
end
@eval function result_eltype(F, Xs)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, result_eltype_generator))
end
