# GLSL functions: the data in uniforms and samplers, the argument `x` and the result `y` as their
# components.

using GPUCompiler: GPUCompiler
using .Compiler: Compiler, @intrinsic, Emitter, Unit, GLSL, def!, line!, unsupported, operands, asuint, select,
                 leaves, construct, fieldpaths, helpercode, emit_body, compile_llvm, device_return_type, constant_code

# what ends the function, and a thrown exception
Compiler.returnstatement(::Emitter{GLSL}) = "return y;"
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

# component `k` of `n`
@intrinsic argument(k::UInt32, n::UInt32)::Float32 "memory(none) speculatable"
@intrinsic result(k::UInt32, n::UInt32, value::Float32)::Nothing "memory(inaccessiblemem: write)"
"""The `k`-th of the `n` components of the variable `v`, a float or a vector."""
component(v, k, n) = n == 1 ? v : "$v.$("xyzw"[k])"
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:argument}, a) = def!(E, inst, component("x", constant(inst, 1), constant(inst, 2)))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:result}, a) = line!(E, "$(component("y", constant(inst, 1), constant(inst, 2))) = $(a[3]);")

@intrinsic texture2(k::UInt32, x::Float32, y::Float32)::Float32 "memory(none) speculatable"
@intrinsic texture3(k::UInt32, x::Float32, y::Float32, z::Float32)::Float32 "memory(none) speculatable"
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:texture2},Val{:texture3}}, a) =
    def!(E, inst, "textureLod(jl_t$(constant(inst, 1)), vec$(length(a) - 1)($(join(a[2:end], ", "))), 0.0).r")

"""
    WebGPU.Texture{K,N}()

In the data of a [`glsl`](@ref) function, the `N`-dimensional texture (2 or 3) of the sampler
`jl_tK`, which the program declares and binds. Called with `N` normalized Float32 coordinates, it
returns the red channel there, at level 0.
"""
struct Texture{K,N}
    function Texture{K,N}() where {K,N}
        N in (2, 3) || throw(ArgumentError("a texture has 2 or 3 dimensions, got $N"))
        new{K,N}()
    end
end
@inline (::Texture{K,2})(x::Float32, y::Float32) where {K} = texture2(UInt32(K), x, y)
@inline (::Texture{K,3})(x::Float32, y::Float32, z::Float32) where {K} = texture3(UInt32(K), x, y, z)

# component `c` of the texel (`x`, `y`)
@intrinsic texel_Float32(k::UInt32, x::UInt32, y::UInt32, c::UInt32)::Float32 "memory(none) speculatable"
@intrinsic texel_Int32(k::UInt32, x::UInt32, y::UInt32, c::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic texel_UInt32(k::UInt32, x::UInt32, y::UInt32, c::UInt32)::UInt32 "memory(none) speculatable"
texel(inst, a) = component("texelFetch(jl_t$(constant(inst, 1)), ivec2($(a[2]), $(a[3])), 0)", constant(inst, 4), 4)
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:texel_Float32},Val{:texel_UInt32}}, a) = def!(E, inst, texel(inst, a))
Compiler.intrinsic!(E::Emitter{GLSL}, inst, ::Val{:texel_Int32}, a) = def!(E, inst, asuint(E, texel(inst, a)))

"""
    WebGPU.TextureArray{T,N,K}(dims)

In the data of a [`glsl`](@ref) function, an array of size `dims` in the texture of the sampler
`jl_tK`, numbered together with those of [`Texture`](@ref). It is indexed like any array, with
`@inbounds`: GLSL cannot report the exception of a bounds check. Indices are Int32, or other
integers that need no 64-bit arithmetic.

An element is a texel, so `T` is 1 to 4 numbers, all Float32, Int32 or UInt32: a number, or a
struct or tuple of them. The sampler is a `sampler2D`, `isampler2D` or `usampler2D` respectively,
whatever `N` is. The texture has one 32-bit channel per number and the contents [`texels`](@ref): the
elements in column-major order fill squares of 128×128 texels, one after another, each row after row.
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

# The side of a square of texels, and the number of squares side by side: together the width 16384,
# the largest that OpenGL 4.1 guarantees. Neighboring elements are close in both directions, which
# GPUs read faster than long rows.
const SQUARE = 0x00000080

"""The column and the row, from 0, of the texel that holds element `i` of an array."""
@inline function texelposition(i)
    square, j = divrem(i % UInt32 - 0x00000001, SQUARE^2)
    row, column = divrem(j, SQUARE)
    squarerow, squarecolumn = divrem(square, SQUARE)
    (SQUARE * squarecolumn + column, SQUARE * squarerow + row)
end

"""
    WebGPU.texels(A::AbstractArray) -> Matrix

The texels of the texture that holds the elements of `A` for a [`TextureArray`](@ref), as OpenGL
takes them: its size is that of the texture. Texels after the last element are undefined.
"""
function texels(A::AbstractArray{T}) where {T}
    squares = cld(length(A), SQUARE^2)
    texture = Matrix{T}(undef, SQUARE .* (min(squares, SQUARE), cld(squares, SQUARE)))
    # consecutive elements in a row of a square are so in memory
    for i in 1:Int(SQUARE):length(A)
        x, y = texelposition(i)
        copyto!(texture, LinearIndices(texture)[x + 1, y + 1], A, i, min(SQUARE, length(A) - i + 1))
    end
    texture
end

@inline function Base.getindex(a::TextureArray{T,N,K}, i::Int) where {T,N,K}
    @boundscheck checkbounds(a, i)
    texelload(T, Val(K), texelposition(i)...)
end

"""The value of type `T` in the texel (`x`, `y`) of the sampler `jl_tK`."""
@generated function texelload(::Type{T}, ::Val{K}, x::UInt32, y::UInt32) where {T,K}
    construct(T, 0, (offset, P) -> :(reinterpret($P, $(Symbol(:texel_, P))($(UInt32(K)), x, y, $(UInt32(offset ÷ 4 + 1))))))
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

"""The argument of type `X`, from its components."""
@generated function argumentload(::Type{X}) where {X}
    n = UInt32(length(leaves(X)))
    construct(X, 0, (offset, _) -> :(argument($(UInt32(offset ÷ 4 + 1)), $n)))
end

"""Store the components of the result `y`."""
@generated function resultstore(y)
    paths = fieldpaths(y, :y)
    stores = [:(result($(UInt32(k)), $(UInt32(length(paths))), $x)) for (k, (_, _, x)) in enumerate(paths)]
    :($(stores...); nothing)
end

"""The body of a GLSL function: `f` of the data and the argument."""
function glsl_entry(f, ::Type{D}, ::Type{X}) where {D,X}
    resultstore(f(uniformload(D), argumentload(X)))
    return
end

"""The GLSL type of a value of type `T` (`what` it is, for the error): 1 to 4 Float32s."""
function vectortype(@nospecialize(T::Type), what)
    n = isbitstype(T) ? length(leaves(T)) : 0
    n in 1:4 && all(((_, P),) -> P === Float32, leaves(T)) ||
        throw(ArgumentError("$what must consist of 1 to 4 Float32s, got $T"))
    ("float", "vec2", "vec3", "vec4")[n]
end

"""The method instance compiled into the GLSL function that computes `f(data::D, x::X)`."""
glsl_source(@nospecialize(F), @nospecialize(D), @nospecialize(X), world) =
    GPUCompiler.methodinstance(typeof(glsl_entry), Tuple{F, Type{D}, Type{X}}, world)

"""GLSL functions named `names` that compute `f(data::D, x::X)` for the functions `f` of types `Fs`."""
function glsl_functions(names, Fs, @nospecialize(D::Type), @nospecialize(X::Type), world::UInt)
    check_uniforms(D)
    argument = vectortype(X, "the argument of GLSL functions")
    GPUCompiler.JuliaContext() do _
        unit = Unit{GLSL}()
        emitted = map(names, Fs) do name, F
            Base.issingletontype(F) || throw(ArgumentError("`$name` captures values, which a GLSL function cannot: pass them in the data"))
            result = vectortype(device_return_type(F, Tuple{D, X}, world), "the result of the GLSL function `$name`")
            _, entry = compile_llvm(glsl_source(F, D, X, world), world)
            body, _ = emit_body(unit, entry)
            "$result $name($argument x) {\n  $result y;\n$body}"
        end
        join([unit.structdecls; helpercode(unit); collect(String, emitted)], "\n") * "\n"
    end
end

"""
    WebGPU.glsl(fs::NamedTuple, D::Type, X::Type) -> String

GLSL functions with the names of `fs`, where `name(x)` computes `fs.name(data::D, x::X)`: the same
text for `#version 410 core` and `#version 300 es`.

- `X` and the result of each function consist of 1 to 4 Float32s: `float`, `vec2`, `vec3` or `vec4`.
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

function glsl_generator(world::UInt, source, self, fs, D, X)
    @nospecialize
    names, Fs = fieldnames(fs), fieldtypes(fs)
    D, X = D.parameters[1], X.parameters[1]
    constant_code(world, source, :glsl, (:fs, :D, :X), glsl_functions(names, Fs, D, X, world),
                  (glsl_source(F, D, X, world) for F in Fs)...)
end
@eval function glsl(fs::NamedTuple, D::Type, X::Type)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, glsl_generator))
end
