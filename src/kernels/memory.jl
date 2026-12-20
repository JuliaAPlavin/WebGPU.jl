# Device memory, two storage buffers of 32-bit words:
# - `heap` (read-write): every array; a device address is a byte offset into it, and word 0 is
#   the error flag, which a thrown exception sets to 1;
# - `args` (read-only): the argument block, the bytes of the kernel's argument tuple in the
#   host's layout.
# Values move field by field at the offsets of the host's layout, so padding is never touched.

using .Compiler: Compiler, @intrinsic, Emitter, WGSL, def!, line!, leaves, construct, fieldpaths

# the heap is memory LLVM cannot see (`inaccessiblemem`), so it never aliases the stack
@intrinsic heap_load(word::UInt32)::UInt32 "memory(inaccessiblemem: read)"
@intrinsic heap_store(word::UInt32, value::UInt32)::Nothing "memory(inaccessiblemem: write)"
Compiler.intrinsic!(E::Emitter{WGSL}, inst, ::Val{:heap_load}, a) = def!(E, inst, "heap[$(a[1])]")
Compiler.intrinsic!(E::Emitter{WGSL}, inst, ::Val{:heap_store}, a) = line!(E, "heap[$(a[1])] = $(a[2]);")
Compiler.intrinsic!(E::Emitter{WGSL}, inst, ::Val{:raise_error}, a) = line!(E, "heap[0] = 1u;")

@intrinsic arg_load(word::UInt32)::UInt32 "memory(none) speculatable"
Compiler.intrinsic!(E::Emitter{WGSL}, inst, ::Val{:arg_load}, a) = def!(E, inst, "args[$(a[1])]")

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
