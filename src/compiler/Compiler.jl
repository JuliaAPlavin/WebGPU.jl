# The compiler: a Julia method instance -> LLVM IR (GPUCompiler) -> the body of a WGSL or GLSL
# function. What the function is for, the code that uses the compiler defines, for its language: its
# device functions, by `@intrinsic`, and how they, `raise_error` and the return are printed, as
# methods of `intrinsic!` and `returnstatement`.
module Compiler

using FlexiMaps: flatmap
using GPUCompiler: GPUCompiler, CompilerJob
using GPUToolbox: GPUToolbox
using LLVM: LLVM

include("layout.jl")
include("intrinsics.jl")
include("math.jl")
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
