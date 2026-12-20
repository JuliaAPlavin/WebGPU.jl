# The device side of `glsl`: the data in uniforms and samplers, the argument `x` and the result `y`
# of the GLSL function as their components.

@intrinsic uniform_Float32(k::UInt32)::Float32 "memory(none) speculatable"
@intrinsic uniform_Int32(k::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic uniform_UInt32(k::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic uniform_Bool(k::UInt32)::UInt32 "memory(none) speculatable"
# component `k` of `n`
@intrinsic argument(k::UInt32, n::UInt32)::Float32 "memory(none) speculatable"
@intrinsic result(k::UInt32, n::UInt32, value::Float32)::Nothing "memory(inaccessiblemem: write)"
@intrinsic texture2(k::UInt32, x::Float32, y::Float32)::Float32 "memory(none) speculatable"
@intrinsic texture3(k::UInt32, x::Float32, y::Float32, z::Float32)::Float32 "memory(none) speculatable"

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

uniform_name(k) = Symbol(:jl_u, k)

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
