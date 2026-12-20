# The compiler: Julia -> LLVM IR (GPUCompiler) -> WGSL or GLSL. It adds the methods of `wgsl`,
# `wgsl_info`, `kernel_info`, `result_eltype` and `glsl` (src/compiler.jl).
module Compiler

using ..WebGPU: WebGPU
using GPUCompiler: GPUCompiler, CompilerJob
using GPUToolbox: GPUToolbox
using LLVM: LLVM

include("target.jl")
include("passes.jl")
include("emitter.jl")
include("language.jl")
include("prelude.jl")
include("instructions.jl")
include("cfg.jl")
include("structure.jl")
include("printer.jl")
include("driver.jl")

end
