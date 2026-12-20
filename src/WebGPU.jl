module WebGPU

using Adapt: Adapt
using wgpu_native_jll: libwgpu_native

export WebGPUArray, WebGPUDeviceArray
public glsl, uniforms, check_uniforms, argumenttype, result_eltype, Texture, TextureArray, texels, leaves

include("compiler/Compiler.jl")

include("kernels/memory.jl")
include("kernels/array.jl")
include("kernels/kernel.jl")
include("kernels/wgsl.jl")

include("glsl.jl")

include("host/executor.jl")
include("host/native.jl")
include("host/js.jl")
include("host/device.jl")
include("host/array.jl")
include("host/launch.jl")

end
