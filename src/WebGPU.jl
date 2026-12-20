module WebGPU

using Adapt: Adapt
using wgpu_native_jll: libwgpu_native

export WebGPUArray, WebGPUDeviceArray

include("device/intrinsics.jl")
include("device/memory.jl")
include("device/array.jl")
include("device/kernel.jl")
include("device/math.jl")
include("device/glsl.jl")
include("compiler.jl")
include("compiler/Compiler.jl")

include("host/executor.jl")
include("host/native.jl")
include("host/js.jl")
include("host/device.jl")
include("host/array.jl")
include("host/launch.jl")

end
