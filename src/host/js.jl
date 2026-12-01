# Browser executor: the WebGPU calls are made by js/webgpu.mjs. In a program compiled to WebAssembly
# by WasmCodegen with `Config(import_libraries = ["webgpu"])`, `ccall((:name, "webgpu"), ...)` is a
# call of the import `webgpu.name`, by the C ABI: an array is passed as a pointer and a byte length,
# which JavaScript reads, or fills, as natively.

"The path of js/webgpu.mjs, the JavaScript module whose `webgpuImports(host)` are the imports of a `JSExecutor`."
const JS_MODULE = normpath(joinpath(@__DIR__, "..", "..", "js", "webgpu.mjs"))

"""
    JSExecutor(; heap_size)

The browser's WebGPU, for a Julia program compiled to WebAssembly by WasmCodegen with
`Config(import_libraries = ["webgpu"])`, which js/webgpu.mjs provides the imports of. The
executor has a device of its own, of a high-performance adapter, with the
WebGPU default limits, and the zero-initialised heap buffer of `heap_size` bytes. Must be
released with `close`.

Its constructor, `create_pipeline` and `heap_read!` wait for the GPU (through JSPI), and are where
the errors of WebGPU calls surface, as a `WebGPUError`: those of `heap_write` and `dispatch` at
the next of them.
"""
mutable struct JSExecutor
    id::Int32            # of the executor in js/webgpu.mjs; 0 once closed
    const heap_size::Int

    function JSExecutor(; heap_size::Integer)
        check_heap_size(heap_size)
        ex = new(ccall((:create, "webgpu"), Int32, ()), heap_size)
        try
            check(ex)
            check_heap_limit(heap_size, ccall((:max_heap_size, "webgpu"), Int64, (Int32,), ex.id))
            ccall((:init_heap, "webgpu"), Cvoid, (Int32, Int64, Int64), ex.id, heap_size, ARGS_CAPACITY)
            check(ex)
        catch
            close(ex)
            rethrow()
        end
        ex
    end
end

struct JSPipeline
    owner::JSExecutor
    id::Int32
end
pipeline_type(::Type{JSExecutor}) = JSPipeline

# the errors JavaScript has seen since the last check, and a lost device, which stays lost
function check(ex::JSExecutor)
    n = ccall((:error_length, "webgpu"), Csize_t, (Int32,), ex.id)
    n == 0 && return
    message = Vector{UInt8}(undef, n)
    ccall((:error_message, "webgpu"), Cvoid, (Int32, Ptr{UInt8}, Csize_t), ex.id, message, n)
    throw(WebGPUError(String(message)))
end

Base.isopen(ex::JSExecutor) = ex.id != 0

"""Release the executor's device and buffers. Idempotent."""
function Base.close(ex::JSExecutor)
    isopen(ex) && ccall((:close, "webgpu"), Cvoid, (Int32,), ex.id)
    ex.id = 0
    nothing
end

"""Compile `wgsl` (entry point `main`) into a compute pipeline using the executor's bind group layout."""
function create_pipeline(ex::JSExecutor, wgsl::String)
    check_open(ex)
    pipeline = ccall((:create_pipeline, "webgpu"), Int32, (Int32, Ptr{UInt8}, Csize_t), ex.id, wgsl, sizeof(wgsl))
    check(ex)
    JSPipeline(ex, pipeline)
end

"""Write the bytes of `x` into the heap at byte `offset`, ordered before all later dispatches and reads."""
function heap_write(ex::JSExecutor, offset::Integer, x::Array)
    check_transfer(ex, offset, x)
    ccall((:heap_write, "webgpu"), Cvoid, (Int32, UInt64, Ptr{Cvoid}, Csize_t), ex.id, offset, x, sizeof(x))
end

"""
    dispatch(ex, pipeline, args, groups)

Run `pipeline` over `groups` workgroups with the argument block, the bytes of the array `args`,
bound at binding 0, written to the argument buffer as a queue operation (see the `NativeExecutor` method).
"""
function dispatch(ex::JSExecutor, pipeline::JSPipeline, args::Array, groups::NTuple{3,Integer})
    check_dispatch(ex, pipeline, args)
    x, y, z = map(UInt32, groups)
    ccall((:dispatch, "webgpu"), Cvoid, (Int32, Int32, Ptr{Cvoid}, Csize_t, UInt32, UInt32, UInt32),
          ex.id, pipeline.id, args, sizeof(args), x, y, z)
end

"""
    heap_read!(out, ex, offset) -> flag

Blocking: waits for all submitted work, then fills `out` with the heap bytes from `offset`, and
returns the error flag (word 0), both copied by one submit into one buffer, mapped once.
"""
function heap_read!(out::Array, ex::JSExecutor, offset::Integer)
    check_transfer(ex, offset, out)
    flag = ccall((:heap_read, "webgpu"), UInt32, (Int32, UInt64, Ptr{Cvoid}, Csize_t), ex.id, offset, out, sizeof(out))
    check(ex)
    flag
end
