# The GPUCompiler target: Julia -> optimized LLVM IR, which the emitter prints as WGSL or GLSL.
# LLVM has no such back-end, so there is no target machine, and the datalayout is ours.

struct ShaderTarget <: GPUCompiler.AbstractCompilerTarget end
struct ShaderParams <: GPUCompiler.AbstractCompilerParams end
const ShaderJob = CompilerJob{ShaderTarget,ShaderParams}

# a triple without library functions, so LLVM introduces no calls of them
GPUCompiler.llvm_triple(::ShaderTarget) = "spirv64-unknown-unknown"
GPUCompiler.llvm_machine(::ShaderTarget) = nothing
# the host's alignments, so that LLVM's offsets match the host's layout; 32-bit integers are
# the only native ones, so that LLVM does not widen arithmetic beyond them
GPUCompiler.llvm_datalayout(::ShaderTarget) = "e-i64:64-i128:128-n32-S128-G1"
GPUCompiler.have_fma(::ShaderTarget, ::Type) = true
# lookup tables would be global constants, and their bitmaps integers of any width
GPUCompiler.optimization_options(::ShaderTarget) = (; switch_to_lookup = false)

GPUCompiler.runtime_module(::ShaderJob) = Runtime
GPUCompiler.isintrinsic(::ShaderJob, fn::String) = startswith(fn, "_shader_")
GPUCompiler.uses_exception_sites(::ShaderJob) = true
GPUCompiler.method_tables(::ShaderJob) = (WebGPU.method_table, GPUToolbox.Overlays.float64_overrides,
                                       GPUToolbox.Overlays.int128_overrides, GPUToolbox.Overlays.throw_overrides)

module Runtime
    import ...WebGPU
    exception_site(::Int32) = WebGPU.raise_error()
    report_oom(::Csize_t) = WebGPU.raise_error()
end

# the exceptions of GPUToolbox's overrides are reported like any other
Base.Experimental.@overlay WebGPU.method_table @noinline GPUToolbox.Overlays.device_throw(::Type{E}, ::Val) where {E} =
    throw(nothing)

GPUCompiler.finish_ir!(job::ShaderJob, mod::LLVM.Module, entry::LLVM.Function) = prepare!(job, mod, entry)

"""The optimized, prepared LLVM module of the method instance `source` in world `world`, and its entry function."""
function compile_llvm(source::Core.MethodInstance, world::UInt)
    mod, meta = GPUCompiler.compile(:llvm, CompilerJob(source, config(; kernel = true), world))
    return mod, meta.entry
end

config(; kernel::Bool) = GPUCompiler.CompilerConfig(ShaderTarget(), ShaderParams(); kernel, always_inline = true)
