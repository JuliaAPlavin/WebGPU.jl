# Values as bytes in the host's layout, written and read primitive field by primitive field (as
# the device does), so that the bytes do not depend on how the host lays out padding.

unsigned_type(n::Int) = only(U for U in (UInt8, UInt16, UInt32, UInt64, UInt128) if sizeof(U) == n)

"""Store the bytes of isbits `x` at byte `offset` (0-based) of `bytes`; padding is left as it is."""
@generated function store_bytes!(bytes::Vector{UInt8}, offset::Int, x::T) where {T}
    isbitstype(T) || error("$T is not isbits")
    stores = map(fieldpaths(T, :x)) do (o, P, v)
        :(bits = reinterpret($(unsigned_type(sizeof(P))), $v);
          $((:(@inbounds bytes[offset + $(o + k + 1)] = (bits >> $(8k)) % UInt8) for k in 0:sizeof(P)-1)...))
    end
    :(checkbounds(bytes, offset+1:offset+$(sizeof(T))); $(stores...); nothing)
end

"""The value of isbits type `T` whose bytes are at byte `offset` (0-based) of `bytes`."""
@generated function load_bytes(::Type{T}, bytes::Vector{UInt8}, offset::Int) where {T}
    isbitstype(T) || error("$T is not isbits")
    function prim(o, P)
        U = unsigned_type(sizeof(P))
        :(reinterpret($P, $(foldl((a, b) -> :($a | $b),
            (:($U(@inbounds bytes[offset + $(o + k + 1)]) << $(8k)) for k in 0:sizeof(P)-1)))))
    end
    :(checkbounds(bytes, offset+1:offset+$(sizeof(T))); $(construct(T, 0, prim)))
end

"""The bytes of `x`, padding zero, as many as fill whole words."""
function word_bytes(x::T) where {T}
    bytes = zeros(UInt8, cld(sizeof(T), 4) * 4)
    store_bytes!(bytes, 0, x)
    bytes
end
