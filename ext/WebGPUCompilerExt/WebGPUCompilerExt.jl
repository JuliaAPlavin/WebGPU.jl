module WebGPUCompilerExt

using WebGPU
using GPUCompiler: GPUCompiler, CompilerJob
using GPUToolbox: GPUToolbox
using LLVM: LLVM

include("target.jl")
include("passes.jl")
include("emitter.jl")
include("prelude.jl")
include("instructions.jl")
include("cfg.jl")
include("structure.jl")
include("printer.jl")
include("driver.jl")

end
