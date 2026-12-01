@testitem "generated identifiers" setup = [Harness] begin
    using StaticArrays
    A = WebGPUDeviceArray{SVector{3,Float32},1}
    src = WebGPU.wgsl(Tuple{typeof(v -> v * Float32(unsafe_trunc(Int64, v[1]) ÷ 3)), A, A})
    body = src[findfirst("fn main(", src)[1]:end]
    @test all(m -> occursin(r"^(v\d+|t\d+|stk)$", m[1]), eachmatch(r"\b(?:let|var) (\w+)", body))
    @test all(m -> occursin(r"^(jl_\w+|main)$", m[1]), eachmatch(r"\bfn (\w+)", src))
    @test occursin("@compute @workgroup_size(64)\nfn main(", src)
    @test occursin("@group(0) @binding(0) var<storage, read> args: array<u32>;", src)
    @test occursin("@group(0) @binding(1) var<storage, read_write> heap: array<u32>;", src)
end

@testitem "non-finite constants and odd integer widths" setup = [Harness] begin
    xs = Float32[1, -2, 0]
    @test isequal(gpu(x -> x + Inf32, Float32, xs), Float32[Inf, Inf, Inf])
    @test isequal(gpu(x -> ifelse(x > 0, NaN32, -Inf32), Float32, xs), Float32[NaN, -Inf, -Inf])
    # LLVM integer types that Julia has no type for are the low bits of a u32
    odd(x) = Base.llvmcall("""
        %a = trunc i32 %0 to i7
        %b = mul i7 %a, 3
        %c = add i7 %b, 100
        %d = ashr i7 %c, 2
        %e = sext i7 %d to i32
        %f = trunc i32 %0 to i1
        %g = zext i1 %f to i32
        %h = shl i32 %g, 16
        %r = or i32 %e, %h
        ret i32 %r""", Int32, Tuple{Int32}, x)
    ns = Int32.(-70:70)
    @test gpu(odd, Int32, ns) == odd.(ns)
    # poison where WGSL's constant evaluation would reject the shader: any value will do
    shifted(x) = Base.llvmcall("""
        %a = shl i32 %0, 40
        %b = udiv i32 %0, 0
        %r = add i32 %a, %b
        ret i32 %r""", Int32, Tuple{Int32}, x)
    @test gpumap(shifted, Int32, ns).flag == 0
end

@testitem "WGSL limits are checked" setup = [Harness] begin
    using StaticArrays
    # stack memory that LLVM cannot eliminate counts as function-scope variables
    A = WebGPUDeviceArray{Float32,1}
    let table = ntuple(Float32, 2100)
        scratch = i -> table[i]
        @test_throws "bytes of function-scope variables, WGSL allows 8192" WebGPU.wgsl(Tuple{typeof(scratch), A, WebGPUDeviceArray{Int32,1}})
    end
    info = WebGPU.wgsl_info(Tuple{typeof(x -> x + 1), A, A})
    @test info.depth < 127 && info.varbytes < 8192 && info.bytes == sizeof(info.wgsl)
end
