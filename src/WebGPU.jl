module WebGPU

using Adapt: Adapt
using Scratch: @get_scratch!
import Downloads, SHA

export WebGPUArray, WebGPUDeviceArray

include("device/intrinsics.jl")
include("device/memory.jl")
include("device/array.jl")
include("device/kernel.jl")
include("device/math.jl")
include("compiler.jl")

include("host/executor.jl")
include("host/native.jl")
include("host/js.jl")
include("host/device.jl")
include("host/array.jl")
include("host/launch.jl")

function __init__()
    register_compiler_hint()
    init_wgpu_native()
end

end
