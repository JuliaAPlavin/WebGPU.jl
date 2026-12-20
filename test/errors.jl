@testitem "assertions and Base's DomainErrors throw on the device" setup = [Harness] begin
    xs = Float32[1, 2, 7, 3]
    @test_throws WebGPU.KernelError gpu(x -> (@assert x < 5; x), Float32, xs)
    @test_throws WebGPU.KernelError gpu(x -> (@assert x < 5 "x is too big"; x), Float32, xs)
    @test_throws WebGPU.KernelError gpu(sind, Float32, Float32[1, -Inf])          # DomainError
    # no exception
    @test gpu(x -> (@assert x < 50; x), Float32, xs) == xs
    @test gpu(x -> sqrt(x), Float32, xs) isa Vector{Float32}
end

@testitem "unsupported constructs are rejected, naming what causes them" begin
    using StaticArrays
    A = WebGPUDeviceArray{Float32,1}
    compile(f, args = (A,)) = WebGPU.wgsl(Tuple{typeof(f), A, args...})
    # Float64 is never demoted; the backtrace leads to the cause
    @test_throws ["Float64 is not supported", "errors.jl"] compile(x -> Float32(Float64(x) * 1.1))
    @test_throws "Float64 is not supported" compile(x -> Float32(sin(Float64(x))))
    @test_throws "Float16 is not supported" compile(x -> Float32(Float16(x) * Float16(2)))
    @test_throws "128-bit integers" compile(x -> Float32(widemul(unsafe_trunc(Int64, x), unsafe_trunc(Int64, -x)) >> 64))
    # Base functions that read lookup tables in host memory
    @test_throws "a pointer into host memory" compile(x -> Float32(ndigits(unsafe_trunc(Int64, x))))
    @test_throws "Float64 is not supported" compile(x -> Float32(isqrt(unsafe_trunc(Int64, x))))
    fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
    @test_throws "could not be inlined" compile(x -> Float32(fib(unsafe_trunc(Int32, x))))
    @test_throws "a pointer into host memory" compile(x -> unsafe_load(Ptr{Float32}(UInt(16))))
    # messages built at run time, and objects that stay on the heap, which GPUCompiler rejects
    @test_throws "unsupported allocation" compile(x -> (@assert x < 5 "x = $x is too big"; x))
    pick(x, i) = (m = MVector{4,Float32}(x, 2x, 3x, 4x); m[i] += 1; m[mod1(i + 1, 4)] * m[i])
    @test_throws "gpu_malloc" compile(pick, (A, WebGPUDeviceArray{Int32,1}))
end

@testitem "unsupported argument and element types" begin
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
