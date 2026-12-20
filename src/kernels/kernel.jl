using .Compiler: Compiler, @intrinsic, Emitter, WGSL, def!

@intrinsic global_id(dim::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic num_workgroups(dim::UInt32)::UInt32 "memory(none) speculatable"
Compiler.intrinsic!(E::Emitter{WGSL}, inst, ::Val{:global_id}, a) = def!(E, inst, "gid[$(a[1])]")
Compiler.intrinsic!(E::Emitter{WGSL}, inst, ::Val{:num_workgroups}, a) = def!(E, inst, "nwg[$(a[1])]")

"""Invocations per workgroup: the shader's `@workgroup_size`."""
const WORKGROUP_SIZE = 64

# workgroups are dispatched as a 2-D grid, so that there can be more than 65535 of them
@inline linear_index() =
    Int(global_id(0x00000000) + global_id(0x00000001) * num_workgroups(0x00000000) * UInt32(WORKGROUP_SIZE)) + 1

"""`out[i] = f(xs[1][i], xs[2][i], ...)` for the invocation's linear index `i`."""
@inline function map_kernel(f, out, xs...)
    i = linear_index()
    i <= length(out) || return
    v = f(map(x -> x[i], xs)...)
    @inbounds out[i] = v
    return
end

"""The shader's entry point: [`map_kernel`](@ref) on the argument block, of type `TT`."""
function entry(::Type{TT}) where {TT<:Tuple}
    map_kernel(argload(TT)...)
    return
end
