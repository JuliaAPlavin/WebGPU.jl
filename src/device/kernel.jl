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
