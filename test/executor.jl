@testmodule Native begin
    using WebGPU: WebGPU, NativeExecutor, NativePipeline, WebGPUError, create_pipeline, heap_write, heap_read!, dispatch,
                  ARGS_CAPACITY

    const HEADER = """
    @group(0) @binding(0) var<storage, read> args: array<u32>;
    @group(0) @binding(1) var<storage, read_write> heap: array<u32>;
    """
    # args = [first word, count, base]: heap[first + i] = base + i
    const FILL = HEADER * """
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
      if (g.x < args[1]) { heap[args[0] + g.x] = args[2] + g.x; }
    }"""
    # args = [first word, count]: sets the error flag (word 0) if any of the f32 values is NaN
    const NANFLAG = HEADER * """
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
      if (g.x < args[1] && (heap[args[0] + g.x] & 0x7fffffffu) > 0x7f800000u) { heap[0] = 1u; }
    }"""

    "The `n` elements of type `T` at heap byte `offset`."
    readback(ex, ::Type{T}, offset, n) where {T} = (out = Vector{T}(undef, n); heap_read!(out, ex, offset); out)

    export WebGPU, NativeExecutor, NativePipeline, WebGPUError, create_pipeline, heap_write, heap_read!, dispatch,
           ARGS_CAPACITY, FILL, NANFLAG, readback
end

@testitem "C layouts and constants match the wgpu-native headers" setup = [Native] begin
    using zig_jll, wgpu_native_jll
    # compiled against the shipped headers by a C compiler, so the expectations are independent of native.jl
    structs = [
        (:StringView, :WGPUStringView), (:ChainedStruct, :WGPUChainedStruct), (:Future, :WGPUFuture),
        (:CallbackInfo, :WGPURequestAdapterCallbackInfo), (:CallbackInfo, :WGPURequestDeviceCallbackInfo),
        (:CallbackInfo, :WGPUBufferMapCallbackInfo), (:CallbackInfo, :WGPUDeviceLostCallbackInfo),
        (:UncapturedErrorCallbackInfo, :WGPUUncapturedErrorCallbackInfo),
        (:RequestAdapterOptions, :WGPURequestAdapterOptions),
        (:QueueDescriptor, :WGPUQueueDescriptor), (:DeviceDescriptor, :WGPUDeviceDescriptor), (:Limits, :WGPULimits),
        (:BufferDescriptor, :WGPUBufferDescriptor), (:BufferBindingLayout, :WGPUBufferBindingLayout),
        (:BindGroupLayoutEntry, :WGPUBindGroupLayoutEntry), (:BindGroupLayoutDescriptor, :WGPUBindGroupLayoutDescriptor),
        (:PipelineLayoutDescriptor, :WGPUPipelineLayoutDescriptor), (:BindGroupEntry, :WGPUBindGroupEntry),
        (:BindGroupDescriptor, :WGPUBindGroupDescriptor), (:ShaderSourceWGSL, :WGPUShaderSourceWGSL),
        (:ShaderModuleDescriptor, :WGPUShaderModuleDescriptor), (:ComputeState, :WGPUComputeState),
        (:ComputePipelineDescriptor, :WGPUComputePipelineDescriptor),
    ]
    jl_structs = [(getfield(WebGPU, T), C) for (T, C) in structs]
    cfield(f) = f == :shader ? :module : f
    constants = [
        (:STYPE_SHADER_SOURCE_WGSL, :WGPUSType_ShaderSourceWGSL), (:CALLBACK_MODE_ALLOW_PROCESS_EVENTS, :WGPUCallbackMode_AllowProcessEvents),
        (:FEATURE_LEVEL_CORE, :WGPUFeatureLevel_Core), (:POWER_PREFERENCE_HIGH_PERFORMANCE, :WGPUPowerPreference_HighPerformance),
        (:STATUS_SUCCESS, :WGPUStatus_Success),
        (:STATUS_SUCCESS, :WGPURequestAdapterStatus_Success), (:STATUS_SUCCESS, :WGPURequestDeviceStatus_Success),
        (:STATUS_SUCCESS, :WGPUMapAsyncStatus_Success),
        (:BUFFER_BINDING_STORAGE, :WGPUBufferBindingType_Storage), (:BUFFER_BINDING_READ_ONLY_STORAGE, :WGPUBufferBindingType_ReadOnlyStorage),
        (:BUFFER_USAGE_MAP_READ, :WGPUBufferUsage_MapRead), (:BUFFER_USAGE_COPY_SRC, :WGPUBufferUsage_CopySrc),
        (:BUFFER_USAGE_COPY_DST, :WGPUBufferUsage_CopyDst), (:BUFFER_USAGE_STORAGE, :WGPUBufferUsage_Storage),
        (:MAP_MODE_READ, :WGPUMapMode_Read), (:SHADER_STAGE_COMPUTE, :WGPUShaderStage_Compute),
    ]
    src = join([
        "#include <stdio.h>\n#include <stddef.h>\n#include \"webgpu/wgpu.h\"\nint main(void) {",
        ["printf(\"%zu" * " %zu"^fieldcount(T) * "\\n\", sizeof($C)" *
         join(", offsetof($C, $(cfield(f)))" for f in fieldnames(T)) * ");" for (T, C) in jl_structs]...,
        ["printf(\"%llu\\n\", (unsigned long long)$C);" for (_, C) in constants]...,
        "return 0; }"], "\n")
    dir = mktempdir()
    write(joinpath(dir, "layout.c"), src)
    run(`$(zig_jll.zig()) cc -I$(joinpath(wgpu_native_jll.artifact_dir, "include")) -o $(joinpath(dir, "layout")) $(joinpath(dir, "layout.c"))`)
    lines = readlines(`$(joinpath(dir, "layout"))`)
    @test length(lines) == length(structs) + length(constants)
    for ((T, C), line) in zip(jl_structs, lines)
        @test (C, parse.(Int, split(line))) == (C, [sizeof(T); collect(Int, fieldoffset.(T, 1:fieldcount(T)))])
    end
    for ((v, C), line) in zip(constants, lines[length(structs)+1:end])
        @test (C, parse(UInt64, line)) == (C, getfield(WebGPU, v))
    end
end

@testitem "heap starts zeroed; write/read round-trips" setup = [Native] begin
    using Random: Xoshiro, rand
    n = 2^20
    ex = NativeExecutor(heap_size = n)
    @test readback(ex, UInt8, 0, n) == zeros(UInt8, n)
    @test readback(ex, UInt8, 0, 0) == UInt8[]
    data = rand(Xoshiro(1), UInt8, n)
    heap_write(ex, 0, data)
    @test readback(ex, UInt8, 0, n) == data
    for (off, len) in [(0, 4), (4, 4), (n - 4, 4), (256, 1000), (12, 65536), (n - 65536, 65536), (n ÷ 2, n ÷ 2)]
        @test readback(ex, UInt8, off, len) == data[off+1:off+len]
    end
    # writes of various sizes and offsets, including the last word
    for (off, len) in [(n - 4, 4), (0, 8), (100, 4096), (n - 1024, 1024)]
        chunk = rand(Xoshiro(off), UInt8, len)
        heap_write(ex, off, chunk)
        data[off+1:off+len] = chunk
    end
    @test readback(ex, UInt8, 0, n) == data
    close(ex)
end

@testitem "arrays move as their memory: elements at the stride of their type" setup = [Native] begin
    ex = NativeExecutor(heap_size = 4096)
    heap_write(ex, 8, Float32[1.5, -2.0])
    @test readback(ex, UInt32, 8, 2) == [0x3fc00000, 0xc0000000]
    heap_write(ex, 16, [0x0123456789abcdef, 0xfedcba9876543210])  # little-endian: low word first
    @test readback(ex, UInt32, 16, 4) == [0x89abcdef, 0x01234567, 0x76543210, 0xfedcba98]
    @test readback(ex, UInt8, 16, 4) == [0xef, 0xcd, 0xab, 0x89]
    heap_write(ex, 32, UInt8[1, 2, 3, 4, 5, 6, 7, 8])
    @test readback(ex, UInt64, 32, 1) == [0x0807060504030201]
    # tuples and structs at the stride of their size, padding included; arrays of any dimensions
    pairs = [(Int32(i), Float32(-i)) for i in 1:6]
    heap_write(ex, 64, reshape(pairs, 2, 3))
    @test readback(ex, Tuple{Int32,Float32}, 64, 6) == pairs
    m = Matrix{Tuple{Int32,Float32}}(undef, 3, 2)
    heap_read!(m, ex, 64)
    @test m == reshape(pairs, 3, 2)
    padded = [(Int64(i), Int32(-i)) for i in 1:3]         # 16 bytes each: 4 of them padding
    heap_write(ex, 128, padded)
    @test readback(ex, Tuple{Int64,Int32}, 128, 3) == padded
    @test readback(ex, UInt32, 128, 12)[[1, 2, 3, 5, 6, 7, 9, 10, 11]] == UInt32[1, 0, 0xffffffff, 2, 0, 0xfffffffe, 3, 0, 0xfffffffd]
    # only arrays of isbits elements
    @test_throws "only arrays of isbits elements" heap_write(ex, 0, [Ref(1)])
    @test_throws "only arrays of isbits elements" heap_read!(Any[1], ex, 0)
    close(ex)
end

@testitem "misaligned and out-of-range requests error" setup = [Native] begin
    ex = NativeExecutor(heap_size = 4096)
    for (off, len) in [(2, 4), (0, 3), (4096, 4), (4092, 8), (-4, 4), (0, 4100)]
        @test_throws ArgumentError heap_read!(zeros(UInt8, max(len, 0)), ex, off)
        @test_throws ArgumentError heap_write(ex, off, zeros(UInt8, max(len, 0)))
    end
    p = create_pipeline(ex, FILL)
    @test_throws ArgumentError dispatch(ex, p, zeros(UInt8, 6), (1, 1, 1))
    @test_throws ArgumentError dispatch(ex, p, zeros(UInt8, ARGS_CAPACITY + 4), (1, 1, 1))
    @test_throws InexactError dispatch(ex, p, zeros(UInt8, 12), (-1, 1, 1))
    @test_throws "only arrays of isbits elements" dispatch(ex, p, [Ref(1)], (1, 1, 1))
    err = try dispatch(ex, p, zeros(UInt8, 12), (70000, 1, 1)) catch e; e end
    @test err isa WebGPUError && occursin("must be less or equal to 65535", err.msg)
    # the executor stays usable after a validation error
    @test readback(ex, UInt8, 0, 8) == zeros(UInt8, 8)
    close(ex)
end

@testitem "heap size limits" setup = [Native] begin
    @test_throws ArgumentError NativeExecutor(heap_size = 0)
    @test_throws ArgumentError NativeExecutor(heap_size = 1022)
    err = try NativeExecutor(heap_size = 128 * 2^20 + 4) catch e; e end
    @test err isa ArgumentError && occursin("exceeds the device limit of 134217728 bytes", err.msg)
    ex = NativeExecutor(heap_size = 128 * 2^20)
    heap_write(ex, 128 * 2^20 - 4, UInt32[0xdeadbeef])
    @test readback(ex, UInt32, 128 * 2^20 - 8, 2) == [0, 0xdeadbeef]
    close(ex)
end

@testitem "WGSL compile errors carry the compiler message" setup = [Native] begin
    ex = NativeExecutor(heap_size = 4096)
    err = try create_pipeline(ex, "fn main( {") catch e; e end
    @test err isa WebGPUError
    @test occursin("parsing error: expected identifier", err.msg)
    @test occursin("fn main( {", err.msg)  # the annotated source line
    err = try create_pipeline(ex, "@compute @workgroup_size(64) fn notmain() {}") catch e; e end
    @test err isa WebGPUError && occursin("main", err.msg)
    # a binding the shared layout does not have
    err = try create_pipeline(ex, "@group(0) @binding(2) var<storage, read_write> x: array<u32>;\n@compute @workgroup_size(64) fn main() { x[0] = 1u; }") catch e; e end
    @test err isa WebGPUError && occursin("binding", lowercase(err.msg))
    p = create_pipeline(ex, FILL)
    dispatch(ex, p, UInt32[1, 2, 5], (1, 1, 1))
    @test readback(ex, UInt32, 0, 3) == [0, 5, 6]
    dispatch(ex, p, [(UInt32(4), (UInt32(2), UInt32(9)))], (1, 1, 1))  # any isbits elements, as their memory
    @test readback(ex, UInt32, 16, 2) == [9, 10]
    close(ex)
end

@testitem "several dispatches before one read each see their own arguments" setup = [Native] begin
    ex = NativeExecutor(heap_size = 2^16)
    p = create_pipeline(ex, FILL)
    dispatch(ex, p, UInt32[64, 4, 10], (1, 1, 1))
    dispatch(ex, p, UInt32[68, 4, 100], (1, 1, 1))
    dispatch(ex, p, UInt32[66, 2, 7], (1, 1, 1))  # overwrites part of the first, so order matters
    @test readback(ex, UInt32, 256, 8) == [10, 11, 7, 8, 100, 101, 102, 103]
    for k in 0:199
        dispatch(ex, p, UInt32[1000 + k, 1, 3k], (1, 1, 1))
    end
    @test readback(ex, UInt32, 4000, 200) == 0:3:597
    # more than one workgroup, in all three dimensions of the grid
    dispatch(ex, p, UInt32[2000, 130, 0], (3, 1, 1))
    @test readback(ex, UInt32, 8000, 131) == [0:129; 0]
    dispatch(ex, p, UInt32[3000, 64, 1], (1, 2, 2))  # extra groups along y and z rewrite the same words
    @test readback(ex, UInt32, 12000, 65) == [1:64; 0]
    close(ex)
end

@testitem "error flag word set by a shader, returned by every read" setup = [Native] begin
    ex = NativeExecutor(heap_size = 4096)
    p = create_pipeline(ex, NANFLAG)
    heap_write(ex, 256, Float32[1, 2, 3, 4, 5])
    dispatch(ex, p, UInt32[64, 5], (1, 1, 1))
    out = zeros(Float32, 5)
    @test heap_read!(out, ex, 256) == 0 && out == [1, 2, 3, 4, 5]
    heap_write(ex, 256 + 12, [NaN32])
    dispatch(ex, p, UInt32[64, 5], (1, 1, 1))
    @test heap_read!(out, ex, 256) == 1 && isequal(out, Float32[1, 2, 3, NaN, 5])
    @test heap_read!(UInt32[], ex, 2048) == 1          # an empty read too
    word = UInt32[7]
    @test heap_read!(word, ex, 0) == 1 && word == [1]  # the flag word itself, also as data
    heap_write(ex, 0, UInt32[0])
    @test heap_read!(UInt32[], ex, 0) == 0
    close(ex)
end

@testitem "close releases everything; closed executors and foreign pipelines are rejected" setup = [Native] begin
    rss() = parse(Int, split(read("/proc/self/statm", String))[2]) * 4096
    function cycle()
        ex = NativeExecutor(heap_size = 16 * 2^20)
        p = create_pipeline(ex, FILL)
        dispatch(ex, p, UInt32[0, 64, 1], (1, 1, 1))
        heap_read!(Vector{UInt8}(undef, 16 * 2^20), ex, 0)  # touches the whole heap so that a leaked one would be resident
        close(ex)
    end
    foreach(_ -> cycle(), 1:10)
    before = rss()
    foreach(_ -> cycle(), 1:30)
    # half of what leaking every executor would hold (16 MiB each): memory pools keep a few freed
    # heaps, in this process for a software adapter
    @test rss() - before < 15 * 16 * 2^20

    ex, other = NativeExecutor(heap_size = 4096), NativeExecutor(heap_size = 4096)
    foreign = create_pipeline(other, FILL)
    @test_throws ArgumentError dispatch(ex, foreign, UInt32[0, 1, 1], (1, 1, 1))
    close(other)
    @test isopen(ex) && !isopen(other)
    close(ex)
    close(ex)  # idempotent
    @test_throws ArgumentError heap_read!(zeros(UInt8, 4), ex, 0)
    @test_throws ArgumentError heap_write(ex, 0, zeros(UInt8, 4))
    @test_throws ArgumentError create_pipeline(ex, FILL)
end
