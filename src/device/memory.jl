# Device memory, two storage buffers of 32-bit words:
# - `heap` (read-write): every array; a device address is a byte offset into it, and word 0 is
#   the error flag, which a thrown exception sets to 1;
# - `args` (read-only): the argument block, the bytes of the kernel's argument tuple in the
#   host's layout.
# Values move field by field at the offsets of the host's layout, so padding is never touched.

"""`(offset, type)` of the primitive fields of `T`, recursively, in layout order."""
function leaves(@nospecialize(T::Type), offset::Int = 0)
    Base.issingletontype(T) && return Tuple{Int,DataType}[]
    isprimitivetype(T) && return [(offset, T)]
    mapreduce(vcat, 1:fieldcount(T); init = Tuple{Int,DataType}[]) do k
        leaves(fieldtype(T, k), offset + Int(fieldoffset(T, k)))
    end
end

"""Expression constructing a `T` at byte `offset`, its primitive fields read by `prim(offset, P)`."""
function construct(@nospecialize(T::Type), offset::Int, prim)
    Base.issingletontype(T) && return T.instance
    isprimitivetype(T) && return prim(offset, T)
    fields = [construct(fieldtype(T, k), offset + Int(fieldoffset(T, k)), prim) for k in 1:fieldcount(T)]
    T <: Tuple ? Expr(:call, tuple, fields...) : Expr(:new, T, fields...)
end

"""Expressions accessing the primitive fields of `v::T`, with their offsets and types."""
function fieldpaths(@nospecialize(T::Type), v, offset::Int = 0)
    Base.issingletontype(T) && return Tuple{Int,DataType,Any}[]
    isprimitivetype(T) && return [(offset, T, v)]
    mapreduce(vcat, 1:fieldcount(T); init = Tuple{Int,DataType,Any}[]) do k
        fieldpaths(fieldtype(T, k), :(getfield($v, $k)), offset + Int(fieldoffset(T, k)))
    end
end

# 4- and 8-byte primitives as words: an 8-byte one is its low word, then its high word
word_expr(P, words) = length(words) == 1 ? :(reinterpret($P, $(words[1]))) :
    :(reinterpret($P, UInt64($(words[1])) | (UInt64($(words[2])) << 32)))

"""Whether `P` is a primitive type device arrays can hold: 4 or 8 bytes, except Float64."""
heap_primitive(P::DataType) = sizeof(P) in (4, 8) && P !== Float64

"""Whether `T` can be the element type of a device array (see [`WebGPUDeviceArray`](@ref))."""
@generated heap_eltype_ok(::Type{T}) where {T} =
    isbitstype(T) && all(((_, P),) -> heap_primitive(P), leaves(T))

"""The value of type `T` at heap byte address `address`."""
@generated function heapload(::Type{T}, address::UInt32) where {T}
    heap_eltype_ok(T) || error("$T is not a heap element type")
    prim(offset, P) = word_expr(P, [:(heap_load(word + $(UInt32(offset ÷ 4 + k)))) for k in 0:sizeof(P) ÷ 4 - 1])
    :(word = address >> 2; $(construct(T, 0, prim)))
end

"""Store `v` at heap byte address `address`."""
@generated function heapstore!(address::UInt32, v::T) where {T}
    heap_eltype_ok(T) || error("$T is not a heap element type")
    stores = map(fieldpaths(T, :v)) do (offset, P, x)
        w = :(word + $(UInt32(offset ÷ 4)))
        sizeof(P) == 4 ? :(heap_store($w, reinterpret(UInt32, $x))) :
            :(bits = reinterpret(UInt64, $x); heap_store($w, bits % UInt32);
              heap_store($w + 0x00000001, (bits >> 32) % UInt32))
    end
    :(word = address >> 2; $(stores...); nothing)
end

"""The argument block, as a value of type `TT`."""
@generated function argload(::Type{TT}) where {TT<:Tuple}
    prim(offset, P) = if sizeof(P) >= 4
        word_expr(P, [:(arg_load($(UInt32(offset ÷ 4 + k)))) for k in 0:sizeof(P) ÷ 4 - 1])
    else   # 1 and 2 bytes, at a static offset in their word
        U = sizeof(P) == 1 ? UInt8 : UInt16
        :(reinterpret($P, (arg_load($(UInt32(offset ÷ 4))) >> $(UInt32(8 * (offset % 4)))) % $U))
    end
    construct(TT, 0, prim)
end
