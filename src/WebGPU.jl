module WebGPU

using Adapt: Adapt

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
include("host/bytes.jl")
include("host/device.jl")
include("host/array.jl")
include("host/launch.jl")

end
