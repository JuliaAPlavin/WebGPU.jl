# Native executor: performs the WebGPU calls through wgpu-native's C API (webgpu.h + wgpu.h).

const WGPU_NATIVE_VERSION = "v29.0.1.1"
const WGPU_NATIVE_ZIP = "wgpu-linux-x86_64-release.zip"
const WGPU_NATIVE_SHA256 = "95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a"

# The wgpu-native release whose headers the structs below were transcribed from, `libwgpu_native.so` and `include/`
# in a scratch space of this package, downloaded by the first NativeExecutor. A stopgap until a wgpu-native JLL exists.
libwgpu::String = ""   # its path there, set by __init__

init_wgpu_native() = global libwgpu = joinpath(@get_scratch!("wgpu-native-$WGPU_NATIVE_VERSION"), "libwgpu_native.so")

function fetch_wgpu_native()
    isfile(libwgpu) && return
    Sys.islinux() && Sys.ARCH === :x86_64 || error("wgpu-native is only fetched for Linux x86_64")
    mktempdir() do tmp
        zip = Downloads.download(
            "https://github.com/gfx-rs/wgpu-native/releases/download/$WGPU_NATIVE_VERSION/$WGPU_NATIVE_ZIP",
            joinpath(tmp, WGPU_NATIVE_ZIP))
        (h = bytes2hex(open(SHA.sha256, zip))) == WGPU_NATIVE_SHA256 ||
            error("$WGPU_NATIVE_ZIP: sha256 $h, expected $WGPU_NATIVE_SHA256")
        run(`unzip -qo $zip lib/libwgpu_native.so 'include/*' -d $(joinpath(tmp, "x"))`)
        mv(joinpath(tmp, "x", "include"), joinpath(dirname(libwgpu), "include"); force = true)
        mv(joinpath(tmp, "x", "lib", "libwgpu_native.so"), libwgpu)   # last: a complete fetch
    end
    nothing
end

"The directory of wgpu-native's library and headers, fetched if not yet."
wgpu_native_dir() = (fetch_wgpu_native(); dirname(libwgpu))

# ---- C ABI subset of wgpu-native v29.0.1.1; the tests check the layouts against the headers

const Handle = Ptr{Cvoid}

struct StringView
    data::Ptr{UInt8}
    length::Csize_t
end
StringView() = StringView(C_NULL, 0)
StringView(s::String) = StringView(pointer(s), sizeof(s))  # caller preserves s
# typemax length means NUL-terminated
Base.String(v::StringView) =
    v.data == C_NULL ? "" : v.length == typemax(Csize_t) ? unsafe_string(v.data) : unsafe_string(v.data, v.length)

struct ChainedStruct
    next::Ptr{Cvoid}
    sType::UInt32
end

struct Future
    id::UInt64
end

# shared by the request-adapter / request-device / map / device-lost callback infos
Base.@kwdef struct CallbackInfo
    nextInChain::Ptr{Cvoid} = C_NULL
    mode::UInt32 = CALLBACK_MODE_ALLOW_PROCESS_EVENTS
    callback::Ptr{Cvoid}
    userdata1::Ptr{Cvoid}
    userdata2::Ptr{Cvoid} = C_NULL
end

Base.@kwdef struct UncapturedErrorCallbackInfo
    nextInChain::Ptr{Cvoid} = C_NULL
    callback::Ptr{Cvoid}
    userdata1::Ptr{Cvoid}
    userdata2::Ptr{Cvoid} = C_NULL
end

Base.@kwdef struct RequestAdapterOptions
    nextInChain::Ptr{Cvoid} = C_NULL
    featureLevel::UInt32 = FEATURE_LEVEL_CORE
    powerPreference::UInt32 = POWER_PREFERENCE_HIGH_PERFORMANCE
    forceFallbackAdapter::UInt32 = 0
    backendType::UInt32 = 0
    compatibleSurface::Handle = C_NULL
end

Base.@kwdef struct AdapterInfo
    nextInChain::Ptr{Cvoid} = C_NULL
    vendor::StringView = StringView()
    architecture::StringView = StringView()
    device::StringView = StringView()
    description::StringView = StringView()
    backendType::UInt32 = 0
    adapterType::UInt32 = 0
    vendorID::UInt32 = 0
    deviceID::UInt32 = 0
    subgroupMinSize::UInt32 = 0
    subgroupMaxSize::UInt32 = 0
end

Base.@kwdef struct QueueDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
end

Base.@kwdef struct DeviceDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
    requiredFeatureCount::Csize_t = 0
    requiredFeatures::Ptr{UInt32} = C_NULL
    requiredLimits::Ptr{Cvoid} = C_NULL  # NULL: the WebGPU default limits
    defaultQueue::QueueDescriptor = QueueDescriptor()
    deviceLostCallbackInfo::CallbackInfo
    uncapturedErrorCallbackInfo::UncapturedErrorCallbackInfo
end

Base.@kwdef struct Limits
    nextInChain::Ptr{Cvoid} = C_NULL
    maxTextureDimension1D::UInt32 = 0
    maxTextureDimension2D::UInt32 = 0
    maxTextureDimension3D::UInt32 = 0
    maxTextureArrayLayers::UInt32 = 0
    maxBindGroups::UInt32 = 0
    maxBindGroupsPlusVertexBuffers::UInt32 = 0
    maxBindingsPerBindGroup::UInt32 = 0
    maxDynamicUniformBuffersPerPipelineLayout::UInt32 = 0
    maxDynamicStorageBuffersPerPipelineLayout::UInt32 = 0
    maxSampledTexturesPerShaderStage::UInt32 = 0
    maxSamplersPerShaderStage::UInt32 = 0
    maxStorageBuffersPerShaderStage::UInt32 = 0
    maxStorageTexturesPerShaderStage::UInt32 = 0
    maxUniformBuffersPerShaderStage::UInt32 = 0
    maxUniformBufferBindingSize::UInt64 = 0
    maxStorageBufferBindingSize::UInt64 = 0
    minUniformBufferOffsetAlignment::UInt32 = 0
    minStorageBufferOffsetAlignment::UInt32 = 0
    maxVertexBuffers::UInt32 = 0
    maxBufferSize::UInt64 = 0
    maxVertexAttributes::UInt32 = 0
    maxVertexBufferArrayStride::UInt32 = 0
    maxInterStageShaderVariables::UInt32 = 0
    maxColorAttachments::UInt32 = 0
    maxColorAttachmentBytesPerSample::UInt32 = 0
    maxComputeWorkgroupStorageSize::UInt32 = 0
    maxComputeInvocationsPerWorkgroup::UInt32 = 0
    maxComputeWorkgroupSizeX::UInt32 = 0
    maxComputeWorkgroupSizeY::UInt32 = 0
    maxComputeWorkgroupSizeZ::UInt32 = 0
    maxComputeWorkgroupsPerDimension::UInt32 = 0
    maxImmediateSize::UInt32 = 0
end

Base.@kwdef struct BufferDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
    usage::UInt64
    size::UInt64
    mappedAtCreation::UInt32 = 0
end

Base.@kwdef struct BufferBindingLayout
    nextInChain::Ptr{Cvoid} = C_NULL
    type::UInt32 = 0
    hasDynamicOffset::UInt32 = 0
    minBindingSize::UInt64 = 0
end

# the zero-filled sampler / texture / storage-texture parts of a layout entry mean "binding not used"
Base.@kwdef struct BindGroupLayoutEntry
    nextInChain::Ptr{Cvoid} = C_NULL
    binding::UInt32
    visibility::UInt64 = SHADER_STAGE_COMPUTE
    bindingArraySize::UInt32 = 0
    buffer::BufferBindingLayout
    sampler::NTuple{2,UInt64} = (0, 0)
    texture::NTuple{3,UInt64} = (0, 0, 0)
    storageTexture::NTuple{3,UInt64} = (0, 0, 0)
end

Base.@kwdef struct BindGroupLayoutDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
    entryCount::Csize_t
    entries::Ptr{BindGroupLayoutEntry}
end

Base.@kwdef struct PipelineLayoutDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
    bindGroupLayoutCount::Csize_t
    bindGroupLayouts::Ptr{Handle}
    immediateSize::UInt32 = 0
end

Base.@kwdef struct BindGroupEntry
    nextInChain::Ptr{Cvoid} = C_NULL
    binding::UInt32
    buffer::Handle
    offset::UInt64 = 0
    size::UInt64
    sampler::Handle = C_NULL
    textureView::Handle = C_NULL
end

Base.@kwdef struct BindGroupDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
    layout::Handle
    entryCount::Csize_t
    entries::Ptr{BindGroupEntry}
end

struct ShaderSourceWGSL
    chain::ChainedStruct
    code::StringView
end

Base.@kwdef struct ShaderModuleDescriptor
    nextInChain::Ptr{Cvoid}
    label::StringView = StringView()
end

Base.@kwdef struct ComputeState
    nextInChain::Ptr{Cvoid} = C_NULL
    shader::Handle  # C field `module`
    entryPoint::StringView
    constantCount::Csize_t = 0
    constants::Ptr{Cvoid} = C_NULL
end

Base.@kwdef struct ComputePipelineDescriptor
    nextInChain::Ptr{Cvoid} = C_NULL
    label::StringView = StringView()
    layout::Handle
    compute::ComputeState
end

const STYPE_SHADER_SOURCE_WGSL = 0x00000002
const CALLBACK_MODE_ALLOW_PROCESS_EVENTS = 0x00000002
const FEATURE_LEVEL_CORE = 0x00000002
const POWER_PREFERENCE_HIGH_PERFORMANCE = 0x00000002
const ADAPTER_TYPE_CPU = 0x00000003
const STATUS_SUCCESS = 0x00000001  # also the Success value of every async callback status enum
const BUFFER_BINDING_STORAGE = 0x00000003
const BUFFER_BINDING_READ_ONLY_STORAGE = 0x00000004
const BUFFER_USAGE_MAP_READ = 0x0001
const BUFFER_USAGE_COPY_SRC = 0x0004
const BUFFER_USAGE_COPY_DST = 0x0008
const BUFFER_USAGE_STORAGE = 0x0080
const MAP_MODE_READ = 0x0001
const SHADER_STAGE_COMPUTE = 0x0004

# wgpu-native aborts the process on a NULL handle, so releases are guarded
macro release(kind, h)
    f = QuoteNode(Symbol(:wgpu, kind, :Release))
    :(let h = $(esc(h)); h == C_NULL || ccall(($f, libwgpu), Cvoid, (Handle,), h) end)
end

# ---- async replies: callbacks write into a Reply passed as userdata1

mutable struct Reply
    status::UInt32  # 0 until the callback ran
    handle::Handle
    message::String
end
Reply() = Reply(0, C_NULL, "")

function on_request(status::UInt32, handle::Handle, message::StringView, reply::Ptr{Cvoid}, ::Ptr{Cvoid})
    r = unsafe_pointer_to_objref(reply)::Reply
    r.status, r.handle, r.message = status, handle, String(message)
    nothing
end

function on_map(status::UInt32, message::StringView, reply::Ptr{Cvoid}, ::Ptr{Cvoid})
    r = unsafe_pointer_to_objref(reply)::Reply
    r.status, r.message = status, String(message)
    nothing
end

reply_info(f, reply::Reply) = CallbackInfo(; callback = f, userdata1 = pointer_from_objref(reply))

# Callbacks run only inside ProcessEvents (CallbackMode AllowProcessEvents), i.e. on this thread.
function await(instance::Handle, reply::Reply, what)
    @ccall libwgpu.wgpuInstanceProcessEvents(instance::Handle)::Cvoid
    reply.status == STATUS_SUCCESS ||
        throw(WebGPUError("$what failed (status $(Int(reply.status))): $(reply.message)"))
    reply
end

# ---- executor

"""
    NativeExecutor(; heap_size)

Device, queue, the zero-initialised heap buffer of `heap_size` bytes and the bind group shared by all
pipelines. Must be released with `close`.
"""
mutable struct NativeExecutor
    instance::Handle
    adapter::Handle
    device::Handle
    queue::Handle
    heap::Handle
    args::Handle
    bind_group_layout::Handle
    pipeline_layout::Handle
    bind_group::Handle
    const heap_size::Int
    const pipelines::Vector{Handle}
    const errors::Vector{String}  # pushed by the device callbacks during API calls
    lost::Union{Nothing,String}   # a lost device stays lost

    function NativeExecutor(; heap_size::Integer)
        isfile(libwgpu) || Base.invokelatest(fetch_wgpu_native)   # once; outside what the constructor's inference covers
        check_heap_size(heap_size)
        ex = new(ntuple(_ -> C_NULL, 9)..., heap_size, Handle[], String[], nothing)
        try
            init!(ex)
        catch
            close(ex)
            rethrow()
        end
        ex
    end
end

struct NativePipeline
    owner::NativeExecutor  # handles of another executor's device abort wgpu-native
    handle::Handle
end
pipeline_type(::Type{NativeExecutor}) = NativePipeline

function on_uncaptured_error(::Ptr{Handle}, ::UInt32, message::StringView, ex::Ptr{Cvoid}, ::Ptr{Cvoid})
    push!((unsafe_pointer_to_objref(ex)::NativeExecutor).errors, String(message))
    nothing
end

function on_device_lost(::Ptr{Handle}, reason::UInt32, message::StringView, ex::Ptr{Cvoid}, ::Ptr{Cvoid})
    (unsafe_pointer_to_objref(ex)::NativeExecutor).lost = "(reason $(Int(reason))) $(String(message))"
    nothing
end

function init!(ex::NativeExecutor)
    ex.instance = @ccall libwgpu.wgpuCreateInstance(C_NULL::Ptr{Cvoid})::Handle
    ex.instance == C_NULL && throw(WebGPUError("wgpuCreateInstance failed"))

    request_cb = @cfunction(on_request, Cvoid, (UInt32, Handle, StringView, Ptr{Cvoid}, Ptr{Cvoid}))
    reply = Reply()
    GC.@preserve reply begin
        @ccall libwgpu.wgpuInstanceRequestAdapter(ex.instance::Handle, Ref(RequestAdapterOptions())::Ref{RequestAdapterOptions},
                                                  reply_info(request_cb, reply)::CallbackInfo)::Future
        ex.adapter = await(ex.instance, reply, "requesting an adapter").handle
    end
    info = Ref(AdapterInfo())
    @ccall(libwgpu.wgpuAdapterGetInfo(ex.adapter::Handle, info::Ref{AdapterInfo})::UInt32) == STATUS_SUCCESS ||
        throw(WebGPUError("wgpuAdapterGetInfo failed"))
    adapter_type, name = info[].adapterType, String(info[].device)
    @ccall libwgpu.wgpuAdapterInfoFreeMembers(info[]::AdapterInfo)::Cvoid
    adapter_type == ADAPTER_TYPE_CPU && throw(WebGPUError("only a software (CPU) adapter is available: $name"))

    desc = DeviceDescriptor(;
        deviceLostCallbackInfo = CallbackInfo(;
            callback = @cfunction(on_device_lost, Cvoid, (Ptr{Handle}, UInt32, StringView, Ptr{Cvoid}, Ptr{Cvoid})),
            userdata1 = pointer_from_objref(ex)),
        uncapturedErrorCallbackInfo = UncapturedErrorCallbackInfo(;
            callback = @cfunction(on_uncaptured_error, Cvoid, (Ptr{Handle}, UInt32, StringView, Ptr{Cvoid}, Ptr{Cvoid})),
            userdata1 = pointer_from_objref(ex)))
    reply = Reply()
    GC.@preserve reply begin
        @ccall libwgpu.wgpuAdapterRequestDevice(ex.adapter::Handle, Ref(desc)::Ref{DeviceDescriptor},
                                                reply_info(request_cb, reply)::CallbackInfo)::Future
        ex.device = await(ex.instance, reply, "requesting a device").handle
    end
    ex.queue = @ccall libwgpu.wgpuDeviceGetQueue(ex.device::Handle)::Handle

    limits = Ref(Limits())
    @ccall(libwgpu.wgpuDeviceGetLimits(ex.device::Handle, limits::Ref{Limits})::UInt32) == STATUS_SUCCESS ||
        throw(WebGPUError("wgpuDeviceGetLimits failed"))
    check_heap_limit(ex.heap_size, min(limits[].maxStorageBufferBindingSize, limits[].maxBufferSize))

    ex.heap = create_buffer(ex, BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST, ex.heap_size)
    ex.args = create_buffer(ex, BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_DST, ARGS_CAPACITY)

    entries = [BindGroupLayoutEntry(; binding = 0, buffer = BufferBindingLayout(; type = BUFFER_BINDING_READ_ONLY_STORAGE)),
               BindGroupLayoutEntry(; binding = 1, buffer = BufferBindingLayout(; type = BUFFER_BINDING_STORAGE))]
    ex.bind_group_layout = GC.@preserve entries @ccall libwgpu.wgpuDeviceCreateBindGroupLayout(ex.device::Handle,
        Ref(BindGroupLayoutDescriptor(; entryCount = length(entries), entries = pointer(entries)))::Ref{BindGroupLayoutDescriptor})::Handle
    layouts = [ex.bind_group_layout]
    ex.pipeline_layout = GC.@preserve layouts @ccall libwgpu.wgpuDeviceCreatePipelineLayout(ex.device::Handle,
        Ref(PipelineLayoutDescriptor(; bindGroupLayoutCount = 1, bindGroupLayouts = pointer(layouts)))::Ref{PipelineLayoutDescriptor})::Handle
    bindings = [BindGroupEntry(; binding = 0, buffer = ex.args, size = ARGS_CAPACITY),
                BindGroupEntry(; binding = 1, buffer = ex.heap, size = ex.heap_size)]
    ex.bind_group = GC.@preserve bindings @ccall libwgpu.wgpuDeviceCreateBindGroup(ex.device::Handle,
        Ref(BindGroupDescriptor(; layout = ex.bind_group_layout, entryCount = length(bindings), entries = pointer(bindings)))::Ref{BindGroupDescriptor})::Handle
    check(ex)
end

create_buffer(ex::NativeExecutor, usage, size) =
    @ccall libwgpu.wgpuDeviceCreateBuffer(ex.device::Handle, Ref(BufferDescriptor(; usage, size))::Ref{BufferDescriptor})::Handle

# wgpu-native reports errors synchronously from the failing call, so checking after each step pinpoints them.
function check(ex::NativeExecutor)
    isnothing(ex.lost) || throw(WebGPUError("device lost: $(ex.lost)"))
    isempty(ex.errors) && return
    msg = join(ex.errors, "\n")
    empty!(ex.errors)
    throw(WebGPUError(msg))
end

Base.isopen(ex::NativeExecutor) = ex.device != C_NULL

"""Release all native objects, including every pipeline created on `ex`. Idempotent."""
function Base.close(ex::NativeExecutor)
    foreach(p -> @release(ComputePipeline, p), ex.pipelines)
    empty!(ex.pipelines)
    @release BindGroup ex.bind_group
    @release PipelineLayout ex.pipeline_layout
    @release BindGroupLayout ex.bind_group_layout
    for b in (ex.args, ex.heap)
        b == C_NULL || @ccall libwgpu.wgpuBufferDestroy(b::Handle)::Cvoid
        @release Buffer b
    end
    @release Queue ex.queue
    @release Device ex.device
    @release Adapter ex.adapter
    @release Instance ex.instance
    ex.instance = ex.adapter = ex.device = ex.queue = ex.heap = ex.args = C_NULL
    ex.bind_group_layout = ex.pipeline_layout = ex.bind_group = C_NULL
    nothing
end

"""Compile `wgsl` (entry point `main`) into a compute pipeline using the executor's bind group layout."""
function create_pipeline(ex::NativeExecutor, wgsl::String)
    check_open(ex)
    src = Ref(ShaderSourceWGSL(ChainedStruct(C_NULL, STYPE_SHADER_SOURCE_WGSL), StringView(wgsl)))
    shader = GC.@preserve wgsl src @ccall libwgpu.wgpuDeviceCreateShaderModule(ex.device::Handle,
        Ref(ShaderModuleDescriptor(; nextInChain = Base.unsafe_convert(Ptr{ShaderSourceWGSL}, src)))::Ref{ShaderModuleDescriptor})::Handle
    entry = "main"
    pipeline = try
        check(ex)
        GC.@preserve entry @ccall libwgpu.wgpuDeviceCreateComputePipeline(ex.device::Handle,
            Ref(ComputePipelineDescriptor(; layout = ex.pipeline_layout,
                                          compute = ComputeState(; shader, entryPoint = StringView(entry))))::Ref{ComputePipelineDescriptor})::Handle
    finally
        @release ShaderModule shader
    end
    try
        check(ex)
    catch
        @release ComputePipeline pipeline
        rethrow()
    end
    push!(ex.pipelines, pipeline)
    NativePipeline(ex, pipeline)
end

"""Write the bytes of `x` into the heap at byte `offset`, ordered before all later dispatches and reads."""
function heap_write(ex::NativeExecutor, offset::Integer, x::Array)
    check_transfer(ex, offset, x)
    @ccall libwgpu.wgpuQueueWriteBuffer(ex.queue::Handle, ex.heap::Handle, offset::UInt64, x::Ptr{Cvoid}, sizeof(x)::Csize_t)::Cvoid
    check(ex)
end

# Record with `encode(encoder)`, finish and submit; an invalid command buffer is never submitted,
# since wgpu-native aborts the process on a failed submit.
function submit(encode, ex::NativeExecutor)
    encoder = @ccall libwgpu.wgpuDeviceCreateCommandEncoder(ex.device::Handle, C_NULL::Ptr{Cvoid})::Handle
    commands = try
        encode(encoder)
        @ccall libwgpu.wgpuCommandEncoderFinish(encoder::Handle, C_NULL::Ptr{Cvoid})::Handle
    finally
        @release CommandEncoder encoder
    end
    try
        check(ex)
        @ccall libwgpu.wgpuQueueSubmit(ex.queue::Handle, 1::Csize_t, Ref(commands)::Ref{Handle})::Cvoid
    finally
        @release CommandBuffer commands
    end
    check(ex)
end

"""
    dispatch(ex, pipeline, args, groups)

Run `pipeline` over `groups` workgroups with the argument block, the bytes of the array `args`,
bound at binding 0. It is written to the single argument buffer as a queue operation, so each submitted dispatch
sees its own bytes however many dispatches precede the next read.
"""
function dispatch(ex::NativeExecutor, pipeline::NativePipeline, args::Array, groups::NTuple{3,Integer})
    check_dispatch(ex, pipeline, args)
    x, y, z = map(UInt32, groups)
    @ccall libwgpu.wgpuQueueWriteBuffer(ex.queue::Handle, ex.args::Handle, 0::UInt64, args::Ptr{Cvoid}, sizeof(args)::Csize_t)::Cvoid
    submit(ex) do encoder
        pass = @ccall libwgpu.wgpuCommandEncoderBeginComputePass(encoder::Handle, C_NULL::Ptr{Cvoid})::Handle
        @ccall libwgpu.wgpuComputePassEncoderSetPipeline(pass::Handle, pipeline.handle::Handle)::Cvoid
        @ccall libwgpu.wgpuComputePassEncoderSetBindGroup(pass::Handle, 0::UInt32, ex.bind_group::Handle, 0::Csize_t, C_NULL::Ptr{UInt32})::Cvoid
        @ccall libwgpu.wgpuComputePassEncoderDispatchWorkgroups(pass::Handle, x::UInt32, y::UInt32, z::UInt32)::Cvoid
        @ccall libwgpu.wgpuComputePassEncoderEnd(pass::Handle)::Cvoid
        @release ComputePassEncoder pass
    end
end

"""
    heap_read!(out, ex, offset) -> flag

Blocking: waits for all submitted work, then fills `out` with the heap bytes from `offset`, and
returns the error flag (word 0), both copied by one submit into one buffer, mapped once.
"""
function heap_read!(out::Array, ex::NativeExecutor, offset::Integer)
    check_transfer(ex, offset, out)
    len = sizeof(out)
    staging = create_buffer(ex, BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST, 4 + len)
    try
        submit(ex) do encoder
            @ccall libwgpu.wgpuCommandEncoderCopyBufferToBuffer(encoder::Handle, ex.heap::Handle, 0::UInt64,
                                                                staging::Handle, 0::UInt64, 4::UInt64)::Cvoid
            @ccall libwgpu.wgpuCommandEncoderCopyBufferToBuffer(encoder::Handle, ex.heap::Handle, offset::UInt64,
                                                                staging::Handle, 4::UInt64, len::UInt64)::Cvoid
        end
        reply = Reply()
        GC.@preserve reply begin
            @ccall libwgpu.wgpuBufferMapAsync(staging::Handle, MAP_MODE_READ::UInt64, 0::Csize_t, (4 + len)::Csize_t,
                reply_info(@cfunction(on_map, Cvoid, (UInt32, StringView, Ptr{Cvoid}, Ptr{Cvoid})), reply)::CallbackInfo)::Future
            check(ex)
            # wgpu.h says WGPUBool, the implementation takes and returns a 1-byte Rust bool
            @ccall(libwgpu.wgpuDevicePoll(ex.device::Handle, true::Bool, C_NULL::Ptr{UInt64})::Bool) ||
                throw(WebGPUError("the queue is not empty after a waiting poll"))
            await(ex.instance, reply, "mapping the read-back buffer")
        end
        mapped = Ptr{UInt8}(@ccall libwgpu.wgpuBufferGetConstMappedRange(staging::Handle, 0::Csize_t, (4 + len)::Csize_t)::Ptr{Cvoid})
        flag = unsafe_load(Ptr{UInt32}(mapped))
        GC.@preserve out unsafe_copyto!(Ptr{UInt8}(pointer(out)), mapped + 4, len)
        @ccall libwgpu.wgpuBufferUnmap(staging::Handle)::Cvoid
        check(ex)
        flag
    finally
        @ccall libwgpu.wgpuBufferDestroy(staging::Handle)::Cvoid
        @release Buffer staging
    end
end
