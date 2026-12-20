@testmodule GLHarness begin
    using WebGPU, ModernGL, Test
    import GLFW
    using Adapt: Adapt, adapt

    # a hidden 4.1 core context, current for every test item
    GLFW.WindowHint(GLFW.VISIBLE, false)
    GLFW.WindowHint(GLFW.CONTEXT_VERSION_MAJOR, 4)
    GLFW.WindowHint(GLFW.CONTEXT_VERSION_MINOR, 1)
    GLFW.WindowHint(GLFW.OPENGL_PROFILE, GLFW.OPENGL_CORE_PROFILE)
    GLFW.WindowHint(GLFW.OPENGL_FORWARD_COMPAT, true)
    const window = GLFW.CreateWindow(16, 16, "WebGPU tests")
    GLFW.MakeContextCurrent(window)

    get1(f, args...) = (r = Ref{GLint}(0); f(args..., r); r[])
    gen(f) = (r = Ref{GLuint}(0); f(1, r); r[])
    glBindVertexArray(gen(glGenVertexArrays))
    glBindFramebuffer(GL_FRAMEBUFFER, gen(glGenFramebuffers))

    function checked(obj, status, getiv, getlog)
        get1(getiv, obj, status) == GL_TRUE && return obj
        log = zeros(UInt8, 4096)
        getlog(obj, length(log), C_NULL, log)
        error("GLSL: ", GC.@preserve log unsafe_string(pointer(log)))
    end
    function shader(kind, src)
        s = glCreateShader(kind)
        GC.@preserve src glShaderSource(s, 1, Ref(pointer(src)), Ref(GLint(ncodeunits(src))))
        glCompileShader(s)
        checked(s, GL_COMPILE_STATUS, glGetShaderiv, glGetShaderInfoLog)
    end
    function program(frag)
        p = glCreateProgram()
        glAttachShader(p, shader(GL_VERTEX_SHADER, """
            #version 410 core
            void main() { gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }
            """))
        glAttachShader(p, shader(GL_FRAGMENT_SHADER, frag))
        glLinkProgram(p)
        checked(p, GL_LINK_STATUS, glGetProgramiv, glGetProgramInfoLog)
    end

    const RGBA32F = (GL_RGBA32F, GL_RGBA, GL_FLOAT)
    "Bind a new texture of the texels `data` (or uninitialized), of `format` as they are, to `unit`."
    function texture(unit, (internalformat, components, type), size, data, filter; target = length(size) == 2 ? GL_TEXTURE_2D : GL_TEXTURE_3D)
        glActiveTexture(GL_TEXTURE0 + unit)
        t = gen(glGenTextures)
        glBindTexture(target, t)
        teximage = length(size) == 2 ? glTexImage2D : glTexImage3D
        teximage(target, 0, internalformat, size..., 0, components, type, data)
        for (k, v) in ((GL_TEXTURE_MIN_FILTER, filter), (GL_TEXTURE_MAG_FILTER, filter), (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                       (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE))
            glTexParameteri(target, k, v)
        end
        t
    end

    """The device side of the arrays of some data: in textures, whose samplers are numbered after `used`."""
    struct ToTextures
        used::Int
        arrays::Vector{Array}
    end
    function Adapt.adapt_storage(to::ToTextures, A::Array{T,N}) where {T,N}
        push!(to.arrays, A)
        WebGPU.TextureArray{T,N,to.used + length(to.arrays)}(size(A))
    end
    const integer_components = (GL_RED_INTEGER, GL_RG_INTEGER, GL_RGB_INTEGER, GL_RGBA_INTEGER)
    arrayformat(::Type{Float32}, n) = ((GL_R32F, GL_RG32F, GL_RGB32F, GL_RGBA32F)[n], (GL_RED, GL_RG, GL_RGB, GL_RGBA)[n], GL_FLOAT)
    arrayformat(::Type{Int32}, n) = ((GL_R32I, GL_RG32I, GL_RGB32I, GL_RGBA32I)[n], integer_components[n], GL_INT)
    arrayformat(::Type{UInt32}, n) = ((GL_R32UI, GL_RG32UI, GL_RGB32UI, GL_RGBA32UI)[n], integer_components[n], GL_UNSIGNED_INT)
    samplertype(::Type{Float32}) = "sampler2DArray"
    samplertype(::Type{Int32}) = "isampler2DArray"
    samplertype(::Type{UInt32}) = "usampler2DArray"
    "Bind a new texture of the elements of `A`, the array behind a `WebGPU.TextureArray`, to `unit`."
    function arraytexture(unit, A::Array{T}) where {T}
        texels = WebGPU.texels(A)
        texture(unit, arrayformat(eltype(T), ncomponents(T)), size(texels), texels, GL_NEAREST; target = GL_TEXTURE_2D_ARRAY)
    end

    uniformtype(::Float32) = "float"
    uniformtype(::Int32) = "int"
    uniformtype(::UInt32) = "uint"
    uniformtype(::Bool) = "bool"
    setuniform(l, v::Float32) = glUniform1f(l, v)
    setuniform(l, v::Union{Int32,Bool}) = glUniform1i(l, v)
    setuniform(l, v::UInt32) = glUniform1ui(l, v)

    ncomponents(T) = sizeof(T) ÷ 4
    "The Float32s of `v`, followed by zeros."
    components(v::T) where {T} = (n = ncomponents(T); (only(reinterpret(NTuple{n,Float32}, [v]))..., ntuple(_ -> 0.0f0, 4 - n)...))
    components(v::Int32) = components(Float32(v))

    fromvec4(x, ::Type{Int32}) = "int($x.x)"
    fromvec4(x, ::Type{X}) where {X} = "$x.$("xyzw"[1:ncomponents(X)])"
    tovec4(y, ::Type{R}) where {R} = "vec4($y$(", 0.0"^(4 - ncomponents(R))))"
    glsltype(::Type{R}) where {R} = ("float", "vec2", "vec3", "vec4")[ncomponents(R)]

    """
        gl(fs, data, xs...; textures = ()) -> NamedTuple

    The [`components`](@ref) of what the GLSL functions of `fs` return for the arguments in `xs`,
    like `map(f, xs...)`, by name; tuples of them for functions of several results.
    `textures[k]` is the array behind `jl_tk`, which `data` has as a `WebGPU.Texture`; the arrays in
    `data` are the next ones.
    """
    function gl(fs::NamedTuple, data, xs::Vector...; textures = ())
        to = ToTextures(length(textures), [])
        data = adapt(to, data)
        samplers = length(textures) + length(to.arrays)
        uniforms = WebGPU.uniforms(data)
        Xs = map(eltype, xs)
        points = length(first(xs))
        text = """
            $(join("uniform $(uniformtype(v)) $k;\n" for (k, v) in pairs(uniforms)))
            $(join("uniform highp sampler$(ndims(t))D jl_t$k;\n" for (k, t) in enumerate(textures)))
            $(join("uniform highp $(samplertype(eltype(eltype(A)))) jl_t$(to.used + k);\n" for (k, A) in enumerate(to.arrays)))
            $(WebGPU.glsl(fs, typeof(data), Xs...))
            """
        # a column per point, a row per argument or result
        texture(0, RGBA32F, (points, length(xs)), stack(x -> components.(x), xs), GL_NEAREST)
        foreach(((k, t),) -> texture(k, arrayformat(eltype(eltype(t)), ncomponents(eltype(t))), size(t), t, GL_LINEAR), enumerate(textures))
        foreach(((k, A),) -> arraytexture(to.used + k, A), enumerate(to.arrays))
        out = texture(samplers + 1, RGBA32F, (points, 4), C_NULL, GL_NEAREST)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out, 0)
        results = map(keys(fs), values(fs)) do name, f
            Rs = WebGPU.resulttypes(WebGPU.result_eltype(typeof(f), Tuple{typeof(data),Xs...}))
            n = length(Rs)
            arguments = [fromvec4("texelFetch(xs, ivec2(gl_FragCoord.x, $(k - 1)), 0)", X) for (k, X) in enumerate(Xs)]
            p = program("""
                #version 410 core
                $text
                uniform highp sampler2D xs;
                out vec4 result;
                void main() {
                  $(join("$(glsltype(R)) y$k;\n" for (k, R) in enumerate(Rs)))
                  y1 = $name($(join([arguments; ["y$k" for k in 2:n]], ", ")));
                  vec4 ys[$n] = vec4[$n]($(join((tovec4("y$k", R) for (k, R) in enumerate(Rs)), ", ")));
                  result = ys[int(gl_FragCoord.y)];
                }
                """)
            glUseProgram(p)
            foreach(((k, v),) -> setuniform(glGetUniformLocation(p, string(k)), v), pairs(uniforms))
            foreach(k -> glUniform1i(glGetUniformLocation(p, "jl_t$k"), k), 1:samplers)
            glViewport(0, 0, points, n)
            glDrawArrays(GL_TRIANGLES, 0, 3)
            r = Matrix{NTuple{4,Float32}}(undef, points, n)
            glReadPixels(0, 0, points, n, GL_RGBA, GL_FLOAT, r)
            glDeleteProgram(p)
            n == 1 ? vec(r) : Tuple.(eachrow(r))
        end
        @test glGetError() == GL_NO_ERROR
        NamedTuple{keys(fs)}(results)
    end

    """Whether the GLSL function of `f` and `f` [`agree`](@ref) on `xs`, within `ulps` or `abstol`."""
    function check_gl(agree, f, data, xs; ulps = 0, abstol = 0.0f0)
        g, c = gl((; f), data, xs).f, map(x -> components(f(data, x)), xs)
        ok = map((a, b) -> all(agree.(a, b; ulps, abstol)), g, c)
        all(ok) || @warn "disagreements" f first(zip(xs[.!ok], g[.!ok], c[.!ok]), 5)
        all(ok)
    end

    export gl, check_gl, components
end

@testitem "GLSL: arithmetic, conversions and math" setup = [Harness, GLHarness] begin
    using StaticArrays
    values = Float32[0, 1, -1, 0.5, -0.5, 1.5, 2.5, -2.5, 3, -7.25, 10, 100.75, -1000, 1f-3, 12345.678]
    xs = vec(tuple.(values, permutedims(values)))
    int(x) = unsafe_trunc(Int32, x)
    uint(x) = int(x) % UInt32
    normal(x) = Base.llvmcall(("""
        declare i1 @llvm.is.fpclass.f32(float, i32 immarg)
        define i8 @entry(float %0) #0 {
          %c = call i1 @llvm.is.fpclass.f32(float %0, i32 264)
          %r = zext i1 %c to i8
          ret i8 %r
        }
        attributes #0 = { alwaysinline }""", "entry"), Bool, Tuple{Float32}, x)
    exact = [(x, y) -> x + y, (x, y) -> x - y, (x, y) -> x * y, (x, y) -> -abs(x), copysign, min, max,
             (x, y) -> floor(x) + ceil(y), (x, y) -> trunc(x), (x, y) -> round(x), (x, y) -> round(x, RoundNearestTiesAway),
             (x, y) -> ((r, o) = Base.add_with_overflow(uint(x) << 20, uint(y) << 20); Float32(r >> 20) + Float32(o)),
             # LLVM intrinsics that Base's functions seldom become
             (x, y) -> Float32(normal(x)), (x, y) -> ccall("llvm.round.f32", llvmcall, Float32, (Float32,), x),
             (x, y) -> sign(x), (x, y) -> clamp(x, -1.0f0, 2.0f0), (x, y) -> sum(modf(x)), (x, y) -> modf(x)[1],
             (x, y) -> sum(Float32.((x < y, x == y, x != y, !(x < y), isnan(x / y), isfinite(x / y))) .* (1, 2, 4, 8, 16, 32)),
             (x, y) -> ifelse((x > 0) & (y > 0) | (x < -1) ⊻ (y < 1), x, y),
             (x, y) -> ifelse(x > 0, Inf32, -Inf32) == y ? x : y,
             # integers of up to 32 bits; divisors that are neither 0 nor -1 throw nothing
             (x, y) -> Float32(int(x) * int(y) - int(y)), (x, y) -> Float32(uint(x) >> 8), (x, y) -> Float32(int(x) >> 1),
             (x, y) -> Float32(rem(int(x), Int32(7))), (x, y) -> Float32(div(int(x), Int32(7))),
             (x, y) -> Float32(uint(x) % UInt32(7)), (x, y) -> Float32(int(x) % Int8), (x, y) -> Float32(int(x) % UInt8),
             (x, y) -> Float32(max(int(x), int(y)) & int(x) | int(y) ⊻ Int32(5)), (x, y) -> Float32(abs(int(x))),
             (x, y) -> Float32(bitrotate(uint(x), int(y)) >> 8), (x, y) -> Float32(bitrotate(uint(x), -int(y)) >> 8), (x, y) -> Float32(cmp(int(x), int(y)) % Int32)]
    for f in exact
        @test check_gl(agree, (_, x) -> f(x...), nothing, xs)
    end
    # comparisons and their negations, of NaNs and infinities too: from memory, and computed
    special = Float32[NaN, Inf, -Inf, 0, 1, -1]
    for op in (<, <=, >, >=, ==, !=), computed in (identity, x -> x / x)
        compared(_, (x, y)) = (x = computed(x); SVector(Float32(op(x, y)), Float32(!op(x, y)), op(x, y) ? x : 7.0f0, op(y, 0.5f0) ? 1.0f0 : 2.0f0))
        pairs = vec(tuple.(special, permutedims(special)))
        @test isequal(gl((; compared), nothing, pairs).compared, map(x -> components(compared(nothing, x)), pairs))
    end
    math = [(x, y) -> x / y, (x, y) -> sqrt(abs(x)), (x, y) -> exp(x / 100), (x, y) -> exp2(x / 100), (x, y) -> log(abs(x) + 1),
            (x, y) -> log2(abs(x) + 1), (x, y) -> (abs(x) + 1)^(y / 1000), (x, y) -> muladd(x, y, 1.0f0), (x, y) -> fma(x, y, 1.0f0),
            hypot, (x, y) -> deg2rad(x), (x, y) -> x^3]
    for f in math
        keep = filter(x -> isfinite(f(x...)), xs)
        @test check_gl(agree, (_, x) -> f(x...), nothing, keep; ulps = 128, abstol = 1f-5)
    end
    angles = [(sin(Float32(i)) * 3, cos(Float32(i)) * 3) for i in 1:100]
    for f in ((x, y) -> sin(x), (x, y) -> cos(x), atan, (x, y) -> atan(x), (x, y) -> asin(x / 3), (x, y) -> acos(x / 3),
              (x, y) -> tanh(x), (x, y) -> sinh(x), (x, y) -> cosh(x), (x, y) -> asinh(x), (x, y) -> tan(x / 3),
              (x, y) -> rem(x, 0.7f0))
        @test check_gl(agree, (_, x) -> f(x...), nothing, angles; ulps = 64, abstol = 1f-3)
    end
end

@testitem "GLSL: control flow and stack memory" setup = [Harness, GLHarness] begin
    xs = Float32[-100, -3, -0.5, 0, 0.5, 1, 3, 17, 200]
    function nested(_, x)
        s = 0.0f0
        for i in Int32(1):Int32(10)
            i == 3 && continue
            for j in Int32(1):i
                j > 4 && break
                s += x * j
                s > 1000 && return -s
            end
        end
        s
    end
    function swapping(_, x)         # values that loops exchange
        a, b = x, 1.0f0
        while a < 50
            a, b = b + 2, a + 3
        end
        a - b
    end
    branches(_, x) = x > 1 ? (x > 10 ? x / 2 : x - 2) : x < -1 ? -x : 4x
    # a tuple indexed at run time is in stack memory
    indexed(_, x) = (t = (x, 2x, 3x, 4x); @inbounds t[unsafe_trunc(Int32, clamp(x, 1, 4))])
    for f in (nested, swapping, branches, indexed)
        @test check_gl(agree, f, nothing, xs)
    end
end

@testitem "GLSL: vectors, uniforms, several functions in one text" setup = [Harness, GLHarness] begin
    using StaticArrays, LinearAlgebra
    struct Blob
        center::SVector{3,Float32}
        inverted::Bool              # followed by padding
        count::Int32
        shape::@NamedTuple{width::Float32, bits::UInt32}
    end
    blob = Blob(SVector(0.5, -1, 2), true, Int32(-3), (width = 1.5f0, bits = 0xfffffff0))
    @test WebGPU.uniforms(blob) ===
          (jl_u1 = 0.5f0, jl_u2 = -1.0f0, jl_u3 = 2.0f0, jl_u4 = true, jl_u5 = Int32(-3), jl_u6 = 1.5f0, jl_u7 = 0xfffffff0)
    value(b, p) = (d = norm(p - b.center) / b.shape.width; b.inverted ? -d : d)
    integers(b, p) = SVector(b.count + p[1], Float32(b.shape.bits >> 4))
    rounded(b, p) = round.(p, RoundNearestTiesAway) + b.center
    widened(b, p) = SVector(p..., round(value(b, p), RoundNearestTiesAway))
    fs = (; value, integers, rounded, widened)
    ps = [SVector{3,Float32}(i / 3, 4 - i, i^2 / 16) for i in 1:40]
    results = gl(fs, blob, ps)
    for (g, f) in zip(results, fs)
        @test all(all(agree.(a, components(f(blob, p)); ulps = 8)) for (a, p) in zip(g, ps))
    end
    text = WebGPU.glsl(fs, Blob, SVector{3,Float32})
    @test count("float jl_nonfinite(uint bits)", text) == 1   # two functions use it
    @test occursin("float value(vec3 x1)", text) && occursin("vec2 integers(vec3 x1)", text) &&
          occursin("vec3 rounded(vec3 x1)", text) && occursin("vec4 widened(vec3 x1)", text)
    # one and two components in
    @test check_gl(agree, (b, x) -> x + b.center[1], blob, Float32[1, 2])
    @test check_gl(agree, (b, x) -> x.b - x.a, blob, [(a = 1.0f0, b = 5.0f0)])
end

@testitem "GLSL: several arguments and results" setup = [Harness, GLHarness] begin
    using StaticArrays
    # arguments of every size, and results of every size
    shade(d, p, uv, n, t, q) = (SVector(p..., d.gain * t), uv .+ n, q[1] - q[4], (q[2], q[3], p.y))
    numbers(d, p, uv, n, t, q) = (t, uv[2], q[3], p.x)      # several results, not a vector
    one(d, p, uv, n, t, q) = (p .* Float32(n ÷ Int32(3)),)
    named(d, p, uv, n, t, q) = (a = t, b = (uv[2], p.x))     # one vector
    branching(d, p, uv, n, t, q) = iseven(n) ? (uv, p.x) : (-uv, 7.0f0)
    fs = (; shade, numbers, one, named, branching)
    data = (; gain = 10.0f0)
    ps = [SVector{3,Float32}(i, i / 2, -i) for i in 1:12]
    uvs = [SVector{2,Float32}(i / 4, i^2) for i in 1:12]
    ns = Int32[0, 1, 2, 3, -1, -3, 100, 2^24, -2^24, 7, 8, 9]
    ts = Float32.(1:12) ./ 8
    qs = [(i, 2.0f0i, 3.0f0i, 0.5f0) for i in Float32.(1:12)]
    g = gl(fs, data, ps, uvs, ns, ts, qs)
    @test g.shade[2] == ((2, 1, -2, 2.5), (1.5, 5, 0, 0), (1.5, 0, 0, 0), (4, 6, 1, 0))
    @test g.shade == map((x...) -> components.(shade(data, x...)), ps, uvs, ns, ts, qs)
    @test g.numbers == map((x...) -> components.(numbers(data, x...)), ps, uvs, ns, ts, qs)
    @test g.one == map((x...) -> components(only(one(data, x...))), ps, uvs, ns, ts, qs)
    @test g.named == map((x...) -> components(named(data, x...)), ps, uvs, ns, ts, qs)
    @test g.branching == map((x...) -> components.(branching(data, x...)), ps, uvs, ns, ts, qs)
    text = WebGPU.glsl(fs, typeof(data), eltype.((ps, uvs, ns, ts, qs))...)
    arguments = "vec3 x1, vec2 x2, int x3, float x4, vec4 x5"
    @test occursin("vec4 shade($arguments, out vec2 y2, out float y3, out vec3 y4) {", text)
    @test occursin("float numbers($arguments, out float y2, out float y3, out float y4) {", text)
    @test occursin("vec3 one($arguments) {", text) && occursin("vec3 named($arguments) {", text)
    @test occursin("vec2 branching($arguments, out float y2) {", text)
end

@testitem "GLSL: textures" setup = [Harness, GLHarness] begin
    using StaticArrays
    # texels of a linear function: linear filtering gives that function between the texel centers
    plane(x, y) = 1 + 2x - 3y
    volume(x, y, z) = plane(x, y) + 5z
    texels(f, size) = [Float32(f(((Tuple(I) .- 0.5) ./ size)...)) for I in CartesianIndices(size)]
    f(d, x) = d.scale * d.flat(x[1], x[2]) + d.solid(x...)
    xs = [(i / 32, j / 32, k / 32) .|> Float32 for i in 4:7:28 for j in 4:5:28 for k in 8:8:24]
    data = (flat = WebGPU.Texture{Float32,2,2}(), scale = 10.0f0, solid = WebGPU.Texture{Float32,3,1}())
    @test WebGPU.uniforms(data) === (jl_u1 = 10.0f0,)
    g = gl((; f), data, xs; textures = (texels(volume, (4, 8, 2)), texels(plane, (8, 4)))).f
    c = map(x -> f((flat = plane, scale = 10.0f0, solid = volume), x), xs)
    @test first.(g) ≈ c rtol = 1f-3
    # values of several components
    channels(v) = SVector{4,Float32}(v, -2v, v + 1, 3)
    @testset "$T" for (n, T) in (2 => SVector{2,Float32}, 3 => SVector{3,Float32}, 4 => SVector{4,Float32}, 4 => NTuple{4,Float32})
        colors(f, size) = [T(channels(v)[1:n]) for v in texels(f, size)]
        sampled(d, x) = (d.flat(x[1], x[2]), d.solid(x...))
        data = (flat = WebGPU.Texture{T,2,1}(), solid = WebGPU.Texture{T,3,2}())
        g = gl((; sampled), data, xs; textures = (colors(plane, (8, 4)), colors(volume, (4, 8, 2)))).sampled
        expected(v) = ntuple(k -> k <= n ? channels(v)[k] : 0.0f0, 4)
        @test stack(first, g) ≈ stack(x -> expected(plane(x[1], x[2])), xs) rtol = 1f-3
        @test stack(last, g) ≈ stack(x -> expected(volume(x...)), xs) rtol = 1f-3
    end
    # one dimension: a texture one texel high
    ramp(x) = 3x - 1
    line = WebGPU.Texture{SVector{2,Float32},1,1}()
    us = Float32.(0:1/64:1)
    g = gl((; sampled = (t, x) -> t(x)), line, us; textures = ([SVector{2,Float32}(v, -2v) for v in texels(ramp, (8,)), _ in 1:1],)).sampled
    @test stack(g) ≈ stack(x -> (v = ramp(clamp(x, 1 / 16, 15 / 16)); (v, -2v, 0, 0)), us) rtol = 1f-3
    for N in (0, 4)
        @test_throws "1 to 3 dimensions, got $N" WebGPU.Texture{Float32,N,1}()
    end
    for T in (Int32, Float64, Tuple{}, NTuple{5,Float32}, Vector{Float32})
        @test_throws "a value of a texture must consist of 1 to 4 Float32s, got $T" WebGPU.Texture{T,2,1}()
    end
    A = WebGPUDeviceArray{Float32,1}
    let t = WebGPU.Texture{Float32,2,1}()
        @test_throws "`texture2` is not supported in WGSL" WebGPU.wgsl(Tuple{typeof(x -> t(x, x)), A, A})
    end
end

@testitem "GLSL: arrays" setup = [Harness, GLHarness] begin
    using StaticArrays, Random
    Random.seed!(1)
    int(x) = unsafe_trunc(Int32, x)
    # two Float32s hold any integer
    high(v::Integer) = Float32(v >> 16)
    low(v::Integer) = Float32(v & 0xffff)
    high(v::Float32) = v
    low(v::Float32) = -v
    element(part, A, x) = map(part, SVector(Tuple(@inbounds A[map(int, x)...])))
    function check_elements(A, Is)
        xs = [Float32.(Tuple(I)) for I in vec(Is)]
        check_gl(agree, (A, x) -> element(high, A, x), A, xs) && check_gl(agree, (A, x) -> element(low, A, x), A, xs)
    end
    @testset "$(typeof(A))" for A in (
            rand(Float32, 7), rand(Int32, 5, 3), rand(UInt32, 4, 3, 2), rand(SVector{2,Float32}, 3, 2, 4, 2),
            rand(SVector{3,Int32}, 4, 5), rand(SVector{4,UInt32}, 2, 3, 4), [(a = i / 8.0f0, b = -i / 3.0f0) for i in 1:9])
        @test check_elements(A, CartesianIndices(A))
        @test check_elements(A, 1:length(A))
    end
    # in a wrapper
    A = PermutedDimsArray(rand(Float32, 4, 3, 2), (3, 1, 2))
    @test check_elements(A, CartesianIndices(A))
    # around the edges of the rows and of the layers; Float32 arguments hold an index in two parts
    at(part, A, (block, offset)) = part(@inbounds A[int(block) * Int32(16384) + int(offset)])
    ends(A, x) = SVector(at(high, A, x), at(low, A, x))
    for (n, size) in (3 => (128, 1, 1), 128 => (128, 1, 1), 129 => (128, 2, 1), 40_000 => (128, 313, 1),
                      128^3 => (128, 16384, 1), 128^3 + 1 => (128, 16384, 2), 2 * 128^3 + 20_000 => (128, 16384, 3))
        long = rand(Int32, n)
        @test Base.size(@inferred WebGPU.texels(long)) == size
        near = [k * 16384 + d for k in (0, 1, 2, 127, 128, 129, 255, 256, 257) for d in (-128, -127, -1, 0, 1, 2, 127, 128, 129, 130, 8192)]
        Is = filter(in(eachindex(long)), [near; rand(1:n, 1000); n])
        @test check_gl(agree, ends, long, [Float32.(fldmod(i, 16384)) for i in Is])
    end
    A = rand(Int32, 20_000, 2)
    @test check_elements(A, [CartesianIndex(i, j) for i in (1, 12768, 12769, 16384, 16385, 20_000) for j in 1:2])
    # the texture itself
    @test WebGPU.texels(Int32.(1:128^3 + 1))[1:128^3 + 1] == 1:128^3 + 1
    @test isempty(WebGPU.texels(Int32[]))
    @test_throws "at most 2^32 elements, got 4294967297" WebGPU.texels(1:2^32 + 1)
    # positions up to 2^32 elements, whose products overflow Int32
    positions(A, x) = @inbounds SVector(Float32.(WebGPU.texelposition(A.dims, map(int, x))))
    let dims = (4096, 1024, 1024), xs = [Float32.((i, j, k)) for i in (1, 129, 4096) for j in (1, 513, 1024) for k in (1, 511, 512, 513, 1024)]
        A = WebGPU.TextureArray{Float32,3,1}(dims)
        shape = CartesianIndices((128, 16384, 2048))
        expected = map(x -> Float32.(Tuple(shape[LinearIndices(dims)[Int.(x)...]]) .- 1), xs)
        @test gl((; f = positions), A, xs).f == components.(expected)
    end

    # indices chosen at run time
    chosen(A, x) = (i = x > 1 ? int(x) : Int32(2); j = int(x + 1); @inbounds A[ntuple(Returns(i), Val(ndims(A)))...] + A[ntuple(k -> k == 1 ? i : j, Val(ndims(A)))...])
    @testset for N in 1:4
        @test check_gl(agree, chosen, rand(Float32, ntuple(Returns(4), N)), Float32.(1:3))
    end
    # one index for arrays of different dimensions
    lookup(d, x) = @inbounds (b = d.table[int(x)]; l = d.level[b]; d.cells[l + Int32(1), l + Int32(1), int(x), b])
    @test check_gl(agree, lookup, (table = rand(Int32(1):Int32(6), 5), level = rand(Int32(0):Int32(2), 6), cells = rand(Float32, 3, 4, 5, 6)), Float32.(1:5))

    # next to a texture and numbers
    plane(x, y) = 1 + 2x - 3y
    data(flat) = (offsets = Int32[3, 0, 2, 1], flat, scale = 10.0f0, colors = rand(Xoshiro(1), SVector{3,Float32}, 4, 2), column = Int32(2))
    color(d, x) = @inbounds d.scale * d.colors[d.offsets[int(4x[1])] + Int32(1), d.column]
    mixed(d, x) = SVector(d.flat(x...), color(d, x)...)
    xs = [(i / 4, j / 8) .|> Float32 for i in 1:3 for j in 1:7]
    g = gl((; mixed), data(WebGPU.Texture{Float32,2,1}()), xs; textures = ([Float32(plane((i - 0.5) / 8, (j - 0.5) / 4)) for i in 1:8, j in 1:4],)).mixed
    c = map(x -> components(mixed(data(plane), x)), xs)
    @test first.(g) ≈ first.(c) rtol = 1f-3
    @test Base.tail.(g) == Base.tail.(c)

    # loops
    function lastbelow(A, x)
        lo, hi = Int32(0), length(A) % Int32 + Int32(1)
        while hi - lo > 1
            mid = (lo + hi) >> 0x00000001
            @inbounds A[mid] <= x ? (lo = mid) : (hi = mid)
        end
        Float32(lo)
    end
    function total(A, x)
        for j in Int32(1):size(A, 2) % Int32, i in Int32(1):size(A, 1) % Int32
            x += @inbounds A[i, j]
        end
        x
    end
    nodes = cumsum(rand(Float32, 100))
    xs = [-1; nodes; nodes .+ 1f-3; 1000]
    @test first.(gl((; lastbelow), nodes, xs).lastbelow) == searchsortedlast.(Ref(nodes), xs)
    @test check_gl(agree, total, Float32[i + 10j for i in 1:4, j in 1:3], Float32[0, 1])

    for T in (Float64, Bool, Tuple{}, NTuple{5,Float32}, Tuple{Float32,Int32}, SVector{2,Int64}, String)
        @test_throws "must consist of 1 to 4 numbers, all Float32, Int32 or UInt32, got $T" WebGPU.TextureArray{T,1,1}((3,))
    end
    D = WebGPUDeviceArray{Float32,1}
    @test_throws "`texel_Float32` is not supported in WGSL" WebGPU.wgsl(Tuple{typeof((A, x) -> @inbounds A[int(x)]), D, WebGPU.TextureArray{Float32,1,1}, D})
end

@testitem "GLSL is recompiled after a method it calls is redefined" begin
    @eval inner(x) = x + 1
    @eval first_(d, x) = inner(x)
    @eval second_(d, x) = 2x
    text() = Base.invokelatest(() -> WebGPU.glsl((; first_, second_), Nothing, Float32))
    a = text()
    @test text() === a
    @eval inner(x) = x + 100
    b = text()
    @test !occursin("100.0f", a) && occursin("100.0f", b)
    @eval second_(d, x) = 300x
    @test occursin("300.0f", text())
end

@testitem "GLSL: unsupported code is rejected, naming what causes it" begin
    message(f, D = Nothing, Xs = (Float32,)) = try
        WebGPU.glsl((; f), D, Xs...)
        "compiled"
    catch e
        sprint(showerror, e)
    end
    @test message((_, x) -> x) == "compiled"
    m = message((_, x) -> (@assert x > 0; x))
    @test startswith(m, "GLSL compilation failed: ") && occursin("may throw an exception", m) && occursin("glsl.jl", m)
    for (f, text) in (((_, x) -> Float32(unsafe_trunc(Int64, x) * 3)) => "64-bit integer arithmetic",
                      ((_, x) -> ldexp(x, Int32(3))) => "ldexp and frexp are not supported in GLSL",
                      ((_, x) -> Float32(count_ones(reinterpret(UInt32, x)))) => "bits of integers are not supported in GLSL",
                      ((_, x) -> Float32(Float64(x) * 1.1)) => "Float64 is not supported in GLSL",
                      ((_, x) -> Float64(x)) => "a result of the GLSL function `f` must consist of 1 to 4 Float32s, got Float64",
                      ((_, x) -> (x, Float64(x))) => "a result of the GLSL function `f` must consist of 1 to 4 Float32s, got Float64",
                      ((_, x) -> (x, ntuple(_ -> x, 5))) => "got $(NTuple{5,Float32})",
                      ((_, x) -> ()) => "got Tuple{}",
                      ((_, x) -> (a = ntuple(_ -> x, 5),)) => "1 to 4 Float32s")
        msg = message(f)
        @test occursin(text, msg) && !occursin("WGSL", msg)
    end
    for X in (Int64, UInt32, Tuple{Int32,Int32}, NTuple{5,Float32})
        @test occursin("an argument of GLSL functions, if not an Int32, must consist of 1 to 4 Float32s, got $X",
                       message((_, x, y) -> x, Nothing, (Float32, X)))
    end
    for T in (Float64, Int64, UInt8)
        @test occursin("a field of type $T", message((_, x) -> x, @NamedTuple{a::Float32, b::T}))
        @test_throws "a field of type $T" WebGPU.uniforms((a = 1.0f0, b = T(1)))
    end
    @test occursin("must be isbits", message((_, x) -> x, Vector{Float32}))
    @test occursin("`heap_load` is not supported in GLSL", message((d, x) -> @inbounds(d[1]), WebGPUDeviceArray{Float32,1}))
    unchecked = message((A, x) -> A[unsafe_trunc(Int32, x)], WebGPU.TextureArray{Float32,1,1})
    @test occursin("checkbounds", unchecked) && occursin("glsl.jl", unchecked)
    let k = 2.0f0
        @test occursin("`f` captures values", message((_, x) -> k * x))
    end
end
