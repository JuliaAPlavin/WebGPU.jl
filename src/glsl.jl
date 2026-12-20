# GLSL functions: the data in uniforms and samplers, the arguments `x1`, `x2`, ... and the results
# `y1`, `y2`, ... as their components.

using GPUCompiler: GPUCompiler
using .Compiler: Compiler, @intrinsic, Emitter, Unit, GLSL, def!, line!, unsupported, operands, asuint, select,
                 leaves, construct, fieldpaths, helpercode, emit_body, compile_llvm, device_return_type, constant_code

# what ends the function, and a thrown exception
Compiler.returnstatement(::Emitter{GLSL}) = "return y1;"
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:raise_error}, a) =
    unsupported(E, "the code may throw an exception, which GLSL cannot report")

"""The integer that operand `k` of `inst`, always a constant, is."""
constant(inst, k) = convert(Int, operands(inst)[k])

@intrinsic uniform_Float32(k::UInt32)::Float32 "memory(none) speculatable"
@intrinsic uniform_Int32(k::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic uniform_UInt32(k::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic uniform_Bool(k::UInt32)::UInt32 "memory(none) speculatable"
uniform_name(k) = Symbol(:jl_u, k)
uniform(inst) = string(uniform_name(constant(inst, 1)))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:uniform_Float32},Val{:uniform_UInt32}}, a) = def!(E, inst, uniform(inst))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:uniform_Int32}, a) = def!(E, inst, asuint(E, uniform(inst)))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:uniform_Bool}, a) = def!(E, inst, select(E, "0u", "1u", uniform(inst)))

# component `k` of the `n` of argument or result `j`
@intrinsic argument_Float32(j::UInt32, k::UInt32, n::UInt32)::Float32 "memory(none) speculatable"
@intrinsic argument_Int32(j::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic result(j::UInt32, k::UInt32, n::UInt32, value::Float32)::Nothing "memory(inaccessiblemem: write)"
"""The `k`-th of the `n` components of the variable `v`, a float or a vector."""
component(v, k, n) = n == 1 ? v : "$v.$("xyzw"[k])"
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:argument_Float32}, a) =
    def!(E, inst, component("x$(constant(inst, 1))", constant(inst, 2), constant(inst, 3)))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:argument_Int32}, a) = def!(E, inst, asuint(E, "x$(constant(inst, 1))"))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:result}, a) =
    line!(E, "$(component("y$(constant(inst, 1))", constant(inst, 2), constant(inst, 3))) = $(a[4]);")

# component `c` of the texture at (`x`, `y`) or (`x`, `y`, `z`)
@intrinsic texture2(k::UInt32, x::Float32, y::Float32, c::UInt32)::Float32 "memory(none) speculatable"
@intrinsic texture3(k::UInt32, x::Float32, y::Float32, z::Float32, c::UInt32)::Float32 "memory(none) speculatable"
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:texture2},Val{:texture3}}, a) =
    def!(E, inst, component("textureLod(jl_t$(constant(inst, 1)), vec$(length(a) - 2)($(join(a[2:end-1], ", "))), 0.0)", constant(inst, length(a)), 4))

"""
    WebGPU.Texture{T,N,K}()

In the data of a [`glsl`](@ref) function, the `N`-dimensional texture (1 to 3) of the sampler
`jl_tK`, which the program declares and binds. Called with `N` normalized Float32 coordinates, it
returns the value there, at level 0: a `T`, which consists of 1 to 4 Float32s, the first channels.

The sampler is a `sampler2D` or a `sampler3D`. WebGL has no 1-D textures: for `N = 1` it is a
`sampler2D` too, of a texture one texel high.
"""
struct Texture{T,N,K}
    function Texture{T,N,K}() where {T,N,K}
        vectortype(T, "a value of a texture")
        N in 1:3 || throw(ArgumentError("a texture has 1 to 3 dimensions, got $N"))
        new{T,N,K}()
    end
end
@inline (::Texture{T,1,K})(x::Float32) where {T,K} = textureload(T, Val(K), x, 0.5f0)
@inline (::Texture{T,2,K})(x::Float32, y::Float32) where {T,K} = textureload(T, Val(K), x, y)
@inline (::Texture{T,3,K})(x::Float32, y::Float32, z::Float32) where {T,K} = textureload(T, Val(K), x, y, z)

"""The value of type `T` at the coordinates `xs` of the sampler `jl_tK`."""
@generated function textureload(::Type{T}, ::Val{K}, xs::Float32...) where {T,K}
    construct(T, 0, (offset, _) -> :($(Symbol(:texture, length(xs)))($(UInt32(K)), xs..., $(UInt32(offset ÷ 4 + 1)))))
end

# component `c` of the texel (`x`, `y`) of layer `z`
@intrinsic texel_Float32(k::UInt32, x::UInt32, y::UInt32, z::UInt32, c::UInt32)::Float32 "memory(none) speculatable"
@intrinsic texel_Int32(k::UInt32, x::UInt32, y::UInt32, z::UInt32, c::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic texel_UInt32(k::UInt32, x::UInt32, y::UInt32, z::UInt32, c::UInt32)::UInt32 "memory(none) speculatable"
texel(inst, a) = component("texelFetch(jl_t$(constant(inst, 1)), ivec3($(join(a[2:4], ", "))), 0)", constant(inst, 5), 4)
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:texel_Float32},Val{:texel_UInt32}}, a) = def!(E, inst, texel(inst, a))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:texel_Int32}, a) = def!(E, inst, asuint(E, texel(inst, a)))

"""
    WebGPU.TextureArray{T,N,K}(dims)

In the data of a [`glsl`](@ref) function, an array of size `dims` in the texture of the sampler
`jl_tK`, numbered together with those of [`Texture`](@ref). It is indexed like any array, with
`@inbounds`: GLSL cannot report the exception of a bounds check. Indices are Int32, or other
integers that need no 64-bit arithmetic.

An element is a texel, so `T` is 1 to 4 numbers, all Float32, Int32 or UInt32: a number, or a
struct or tuple of them. The sampler is a `sampler2DArray`, `isampler2DArray` or `usampler2DArray`
respectively, whatever `N` is. The texture has one 32-bit channel per number and the contents
[`texels`](@ref): the elements in column-major order fill the rows of 128 texels, 16384 rows a layer.
"""
struct TextureArray{T,N,K} <: AbstractArray{T,N}
    dims::NTuple{N,Int32}

    function TextureArray{T,N,K}(dims) where {T,N,K}
        Ps = isbitstype(T) ? last.(leaves(T)) : []
        length(Ps) in 1:4 && allequal(Ps) && first(Ps) in (Float32, Int32, UInt32) || throw(ArgumentError(
            "an element of an array in a texture must consist of 1 to 4 numbers, all Float32, Int32 or UInt32, got $T"))
        new{T,N,K}(dims)
    end
end

Base.size(a::TextureArray) = map(Int, a.dims)
Base.IndexStyle(::Type{<:TextureArray}) = IndexLinear()

# The size of a layer, in texels. The height and 2048 layers are the largest that OpenGL 4.1 guarantees:
# together 2^32 elements, as many as 32 bits count. Short rows keep neighboring elements close in both
# directions, which GPUs read faster than long rows.
const WIDTH, HEIGHT = 0x00000080, 0x00004000

"""
The column, the row and the layer, from 0, of the texel that holds the element `I` of an array of
size `dims`: one linear index, or an index for each dimension.
"""
@inline function texelposition(dims, I)
    # in 32 bits from the start: GLSL has no 64-bit integers
    j = foldr(((i, n), rest) -> i % UInt32 - 0x00000001 + n % UInt32 * rest, map(tuple, I, dims); init = 0x00000000)
    (j % WIDTH, j ÷ WIDTH % HEIGHT, j ÷ (WIDTH * HEIGHT))
end

"""
    WebGPU.texels(A::AbstractArray) -> Array{eltype(A),3}

The texels of the texture that holds the elements of `A` for a [`TextureArray`](@ref), as OpenGL
takes them: its size is that of the texture. Texels after the last element are undefined.
"""
function texels(A::AbstractArray{T}) where {T}
    length(A) <= 2^32 || throw(ArgumentError("an array in a texture has at most 2^32 elements, got $(length(A))"))
    rows = cld(length(A), WIDTH)
    copyto!(Array{T}(undef, WIDTH, min(rows, HEIGHT), cld(rows, HEIGHT)), A)
end

@inline function Base.getindex(a::TextureArray{T,N,K}, I::Integer...) where {T,N,K}
    @boundscheck checkbounds(a, I...)
    texelload(T, Val(K), texelposition(a.dims, I)...)
end

"""The value of type `T` in the texel (`x`, `y`) of layer `z` of the sampler `jl_tK`."""
@generated function texelload(::Type{T}, ::Val{K}, x::UInt32, y::UInt32, z::UInt32) where {T,K}
    construct(T, 0, (offset, P) -> :(reinterpret($P, $(Symbol(:texel_, P))($(UInt32(K)), x, y, z, $(UInt32(offset ÷ 4 + 1))))))
end

"""Throw an `ArgumentError` unless the data of a GLSL function can be of type `D`."""
function check_uniforms(@nospecialize(D::Type))
    isbitstype(D) || throw(ArgumentError("the data of a GLSL function must be isbits, got $D"))
    for (_, P) in leaves(D)
        P in (Float32, Int32, UInt32, Bool) || throw(ArgumentError(
            "a field of type $P in the data $D of a GLSL function: only Float32, Int32, UInt32 and Bool are supported"))
    end
end

"""
    WebGPU.uniforms(data) -> NamedTuple

The values of the uniforms that the GLSL functions of [`glsl`](@ref) read `data` from, by name.
"""
@generated function uniforms(data)
    check_uniforms(data)
    values = [x for (_, _, x) in fieldpaths(data, :data)]
    :(NamedTuple{$(ntuple(uniform_name, length(values)))}(($(values...),)))
end

"""The data of type `D`, from the uniforms."""
@generated function uniformload(::Type{D}) where {D}
    index = Dict(offset => UInt32(k) for (k, (offset, _)) in enumerate(leaves(D)))
    prim(offset, P) = P === Float32 ? :(uniform_Float32($(index[offset]))) :
        P === Bool ? :(uniform_Bool($(index[offset])) != 0x00000000) :
        :(reinterpret($P, $(Symbol(:uniform_, P))($(index[offset]))))
    construct(D, 0, prim)
end

"""The arguments of the types in the tuple type `Xs`, from their components."""
@generated function argumentsload(::Type{Xs}) where {Xs}
    arguments = map(enumerate(fieldtypes(Xs))) do (j, X)
        n = UInt32(length(leaves(X)))
        construct(X, 0, (offset, P) -> P === Int32 ? :(reinterpret(Int32, argument_Int32($(UInt32(j))))) :
            :(argument_Float32($(UInt32(j)), $(UInt32(offset ÷ 4 + 1)), $n)))
    end
    :(($(arguments...),))
end

"""The types of the results in a returned `T`: the elements of a tuple, or `T` itself."""
resulttypes(@nospecialize(T::Type)) = isbitstype(T) && T <: Tuple{Any,Vararg} ? fieldtypes(T) : (T,)

"""Store the components of the results in the returned `y`."""
@generated function resultsstore(y)
    numbers = [(j, k, length(leaves(R))) for (j, R) in enumerate(resulttypes(y)) for k in eachindex(leaves(R))]
    stores = map((jkn, (_, _, x)) -> :(result($(UInt32.(jkn)...), $x)), numbers, fieldpaths(y, :y))
    :($(stores...); nothing)
end

"""The body of a GLSL function: `f` of the data and the arguments."""
function glsl_entry(f, ::Type{D}, ::Type{Xs}) where {D,Xs}
    resultsstore(f(uniformload(D), argumentsload(Xs)...))
    return
end

"""The GLSL type of a value of type `T` (`what` it is, for the error): 1 to 4 Float32s."""
function vectortype(@nospecialize(T::Type), what)
    n = isbitstype(T) ? length(leaves(T)) : 0
    n in 1:4 && all(((_, P),) -> P === Float32, leaves(T)) ||
        throw(ArgumentError("$what must consist of 1 to 4 Float32s, got $T"))
    ("float", "vec2", "vec3", "vec4")[n]
end

"""The GLSL type of an argument of type `X`."""
argumenttype(@nospecialize(X::Type)) =
    X === Int32 ? "int" : vectortype(X, "an argument of GLSL functions, if not an Int32,")

"""The method instance compiled into the GLSL function that computes `f(data::D, xs::Xs...)`."""
glsl_source(@nospecialize(F), @nospecialize(D), @nospecialize(Xs), world) =
    GPUCompiler.methodinstance(typeof(glsl_entry), Tuple{F, Type{D}, Type{Xs}}, world)

"""GLSL functions named `names` that compute `f(data::D, xs::Xs...)` for the functions `f` of types `Fs`."""
function glsl_functions(names, Fs, @nospecialize(D::Type), @nospecialize(Xs::Type{<:Tuple}), world::UInt)
    check_uniforms(D)
    arguments = ["$(argumenttype(X)) x$j" for (j, X) in enumerate(fieldtypes(Xs))]
    GPUCompiler.JuliaContext() do _
        unit = Unit{GLSL}()
        emitted = map(names, Fs) do name, F
            Base.issingletontype(F) || throw(ArgumentError("`$name` captures values, which a GLSL function cannot: pass them in the data"))
            R = device_return_type(F, Tuple{D, fieldtypes(Xs)...}, world)
            returned, others... = map(T -> vectortype(T, "a result of the GLSL function `$name`"), resulttypes(R))
            outs = ["out $T y$(k + 1)" for (k, T) in enumerate(others)]
            _, entry = compile_llvm(glsl_source(F, D, Xs, world), world)
            body, _ = emit_body(unit, entry)
            "$returned $name($(join([arguments; outs], ", "))) {\n  $returned y1;\n$body}"
        end
        join([unit.structdecls; helpercode(unit); collect(String, emitted)], "\n") * "\n"
    end
end

"""
    WebGPU.glsl(fs::NamedTuple, D::Type, Xs::Type...) -> String

GLSL functions with the names of `fs`, where `name(x1, x2, ...)` computes
`fs.name(data::D, x1::X1, x2::X2, ...)`: the same text for `#version 410 core` and `#version 300 es`.

- An argument or a result consists of 1 to 4 Float32s: `float`, `vec2`, `vec3` or `vec4`. An
  argument may also be an Int32: `int`.
- A returned tuple is several results, one per element; anything else is one. The GLSL function
  returns the first and gives the others in `out` parameters: `vec4 name(vec3 x1, out float y2)`.
- The primitive fields of `D`, which are Float32, Int32, UInt32 or Bool, are read from the uniforms
  `jl_u1`, `jl_u2`, ...: [`uniforms`](@ref) gives their values. A [`Texture`](@ref) or a
  [`TextureArray`](@ref) in `D` reads a sampler. The program declares the uniforms and the
  samplers before this text, and for `#version 300 es` the default precision `highp` of `float`,
  `int` and its samplers.
- The functions capture nothing. GLSL cannot report exceptions, so code that may throw one is
  an error, as is 64-bit integer arithmetic.

A constant of the calling code, compiled when it is, in its world. A generated function, recompiled
after a method it calls is redefined.
"""
function glsl end

function glsl_generator(world::UInt, source, self, fs, D, Xs)
    @nospecialize
    names, Fs = fieldnames(fs), fieldtypes(fs)
    D, Xs = D.parameters[1], Tuple{(X.parameters[1] for X in Xs)...}
    constant_code(world, source, :glsl, (:fs, :D, :Xs), glsl_functions(names, Fs, D, Xs, world),
                  (glsl_source(F, D, Xs, world) for F in Fs)...)
end
@eval function glsl(fs::NamedTuple, D::Type, Xs::Type...)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, glsl_generator))
end
