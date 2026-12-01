# The WGSL compiler: Julia -> LLVM IR (GPUCompiler) -> WGSL. It adds the methods of `wgsl`,
# `wgsl_info`, `kernel_info` and `result_eltype` (src/compiler.jl).
module Compiler

using ..WebGPU: WebGPU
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
