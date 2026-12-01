@testitem "exceptions set the error flag and end the invocation" setup = [Harness] begin
    xs = Float32[1, 2, 7, 3]
    # the flag is the only effect of an exception: the other invocations write their results
    r = gpumap(x -> x > 5 ? throw(ArgumentError("too big")) : 2x, Float32, xs)
    @test r.flag == 1 && r.out == Float32[2, 4, 0, 6]
    @test gpumap(x -> (@assert x < 5; x), Float32, xs).flag == 1
    @test gpumap(x -> (@assert x < 5 "x is too big"; x), Float32, xs).flag == 1
    @test gpumap(x -> x > 5 ? error("too big") : x, Float32, xs).flag == 1
    @test gpumap(x -> sind(x * Inf32), Float32, xs).flag == 1          # DomainError
    @test gpumap(x -> (@assert x < 50; x), Float32, xs).flag == 0
    # no exception
    @test gpumap(x -> sqrt(x), Float32, xs).flag == 0
end

@testitem "unsupported constructs are rejected, naming what causes them" setup = [Harness] begin
    using StaticArrays
    A = WebGPUDeviceArray{Float32,1}
    message(f, args = (A,)) = try
        WebGPU.wgsl(Tuple{typeof(f), A, args...})
        "compiled"
    catch e
        sprint(showerror, e)
    end
    # Float64 is never demoted; the backtrace leads to the cause
    m = message(x -> Float32(Float64(x) * 1.1))
    @test occursin("Float64 is not supported", m) && occursin("errors.jl", m)
    @test occursin("Float64 is not supported", message(x -> Float32(sin(Float64(x)))))
    @test occursin("Float16 is not supported", message(x -> Float32(Float16(x) * Float16(2))))
    @test occursin("128-bit integers", message(x -> Float32(widemul(unsafe_trunc(Int64, x), unsafe_trunc(Int64, -x)) >> 64)))
    # Base functions that read lookup tables in host memory
    @test occursin("a pointer into host memory", message(x -> Float32(ndigits(unsafe_trunc(Int64, x)))))
    @test occursin("Float64 is not supported", message(x -> Float32(isqrt(unsafe_trunc(Int64, x)))))
    fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
    @test occursin("could not be inlined", message(x -> Float32(fib(unsafe_trunc(Int32, x)))))
    @test occursin("a pointer into host memory", message(x -> unsafe_load(Ptr{Float32}(UInt(16)))))
    # messages built at run time, and objects that stay on the heap, which GPUCompiler rejects
    @test occursin("unsupported allocation", message(x -> (@assert x < 5 "x = $x is too big"; x)))
    pick(x, i) = (m = MVector{4,Float32}(x, 2x, 3x, 4x); m[i] += 1; m[mod1(i + 1, 4)] * m[i])
    @test occursin("gpu_malloc", message(pick, (A, WebGPUDeviceArray{Int32,1})))
end

@testitem "unsupported argument and element types" setup = [Harness] begin
    A = WebGPUDeviceArray{Float32,1}
    for T in (Float64, Bool, Int8, Int16, UInt16, Union{Int32,Float32}, Tuple{Float32,Bool}, Ref{Int32})
        @test_throws "cannot be the element type of a device array" WebGPUDeviceArray{T,1}(0x00000010, (0x00000004,))
    end
    @test_throws "multiple of 4" WebGPUDeviceArray{Float32,1}(0x00000011, (0x00000004,))
    # types that do not come from a constructed array are checked too
    @test_throws "cannot be the element type" WebGPU.wgsl(Tuple{typeof(identity), A, WebGPUDeviceArray{Float64,1}})
    @test_throws "kernel arguments must be isbits" WebGPU.wgsl(Tuple{typeof(identity), A, Vector{Float32}})
    let v = [1.0f0]
        @test_throws "kernel arguments must be isbits" WebGPU.wgsl(Tuple{typeof(x -> x + v[1]), A, A})
    end
    big = Int128(1)
    @test_throws "16-byte Int128" WebGPU.wgsl(Tuple{typeof(x -> x), A, A, typeof(big)})
end

@testitem "the compiler is an extension" begin
    # without GPUCompiler, LLVM and GPUToolbox, `wgsl` has no methods, and says how to get them
    project = dirname(Base.active_project())
    code = "using WebGPU; try; WebGPU.wgsl(Tuple{}); catch e; showerror(stdout, e); end"
    out = read(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $code`, String)
    @test occursin("MethodError", out) && occursin("load GPUCompiler, LLVM and GPUToolbox", out)
end
