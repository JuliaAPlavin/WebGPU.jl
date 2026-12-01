# The argument block: a value as bytes in the host's layout, written primitive field by primitive
# field (as the device reads it), so that its padding is zero.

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

"""The bytes of `x`, padding zero, as many as fill whole words."""
function word_bytes(x::T) where {T}
    bytes = zeros(UInt8, cld(sizeof(T), 4) * 4)
    store_bytes!(bytes, 0, x)
    bytes
end
