# The GPUCompiler target: Julia -> optimized LLVM IR, which the emitter prints as WGSL. LLVM has
# no WGSL back-end, so there is no target machine, and the datalayout is ours.

struct WGSLTarget <: GPUCompiler.AbstractCompilerTarget end
struct WGSLParams <: GPUCompiler.AbstractCompilerParams end
const WGSLJob = CompilerJob{WGSLTarget,WGSLParams}

# a triple without library functions, so LLVM introduces no calls of them
GPUCompiler.llvm_triple(::WGSLTarget) = "spirv64-unknown-unknown"
GPUCompiler.llvm_machine(::WGSLTarget) = nothing
# the host's alignments, so that LLVM's offsets match the host's layout; 32-bit integers are
# the only native ones, so that LLVM does not widen arithmetic beyond them
GPUCompiler.llvm_datalayout(::WGSLTarget) = "e-i64:64-i128:128-n32-S128-G1"
GPUCompiler.have_fma(::WGSLTarget, ::Type) = true
# lookup tables would be global constants, and their bitmaps integers of any width
GPUCompiler.optimization_options(::WGSLTarget) = (; switch_to_lookup = false)

GPUCompiler.runtime_module(::WGSLJob) = Runtime
GPUCompiler.isintrinsic(::WGSLJob, fn::String) = startswith(fn, "_wgsl_")
GPUCompiler.uses_exception_sites(::WGSLJob) = true
GPUCompiler.method_tables(::WGSLJob) = (WebGPU.method_table, GPUToolbox.Overlays.float64_overrides,
                                       GPUToolbox.Overlays.int128_overrides, GPUToolbox.Overlays.throw_overrides)

module Runtime
    import ...WebGPU
    exception_site(::Int32) = WebGPU.raise_error()
    report_oom(::Csize_t) = WebGPU.raise_error()
end

# the exceptions of GPUToolbox's overrides are reported like any other
Base.Experimental.@overlay WebGPU.method_table @noinline GPUToolbox.Overlays.device_throw(::Type{E}, ::Val) where {E} =
    throw(nothing)

GPUCompiler.finish_ir!(job::WGSLJob, mod::LLVM.Module, entry::LLVM.Function) = prepare!(job, mod, entry)

"""The optimized, prepared LLVM module of `WebGPU.entry(TT)` in world `world`, and its entry function's name."""
function compile_llvm(@nospecialize(TT::Type{<:Tuple}), world::UInt)
    WebGPU.check_argument_types(TT)
    source = GPUCompiler.methodinstance(typeof(WebGPU.entry), Tuple{Type{TT}}, world)
    mod, meta = GPUCompiler.compile(:llvm, CompilerJob(source, config(; kernel = true), world))
    return mod, LLVM.name(meta.entry)
end

config(; kernel::Bool) = GPUCompiler.CompilerConfig(WGSLTarget(), WGSLParams(); kernel, always_inline = true)
