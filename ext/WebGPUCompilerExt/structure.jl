# Structured control flow from the CFG after StructurizeCFG, by a walk along post-dominators:
# a two-way branch is an `if`/`else` whose arms end where the branch's immediate post-dominator
# begins, after which the walk continues; a loop header is a `loop`, whose single exit block
# (StructurizeCFG leaves one) follows it, a branch back to the header is a `continue`, and one to
# the exit a `break`. Every block is printed once.

abstract type Node end
struct Code <: Node; block::Int; end                   # the instructions of a block
struct Moves <: Node; from::Int; to::Int; end           # phi assignments for an edge
struct Seq <: Node; items::Vector{Node}; end
struct If <: Node                                       # if (cond) {then} else {otherwise}
    block::Int                                          # whose terminator has the condition
    then::Seq
    otherwise::Seq                                      # not printed when empty
end
struct Loop <: Node; header::Int; body::Seq; end
struct Break <: Node; end
struct Continue <: Node; end
struct Return <: Node; end

seq(items::Node...) = Seq(reduce(vcat, (x isa Seq ? x.items : Node[x] for x in items); init = Node[]))

"""The exit block of the loop with header `h`."""
function loopexit(c::CFG, h::Int)
    exits = unique(s for b in eachindex(c.blocks) if inloop(c, b, h) for s in c.succ[b] if !inloop(c, s, h))
    length(exits) == 1 || error("a loop with $(length(exits)) exit blocks after StructurizeCFG")
    only(exits)
end

"""The structured code of the entry function."""
structure(c::CFG) = walk(c, ipostdominators(c), 1, 0, Tuple{Int,Int}[])

"""
The code from block `b` until block `stop` (exclusive), a branch to an enclosing loop's header
or exit, or a return. `loops` are the (header, exit) of the loops around, innermost last.
"""
function walk(c::CFG, pdom, b, stop, loops; inheader = false)
    items = Node[]
    while true
        if !inheader && !isempty(loops)
            h, e = loops[end]
            b == h && return seq(items..., Continue())
            b == e && return seq(items..., Break())
            any(l -> b in l, loops[1:end-1]) && error("a branch out of nested loops after StructurizeCFG")
        end
        b == stop && return Seq(items)
        if !inheader && isheader(c, b)
            e = loopexit(c, b)
            push!(items, Loop(b, walk(c, pdom, b, 0, [loops; (b, e)]; inheader = true)))
            b = e
            continue
        end
        inheader = false
        push!(items, Code(b))
        t = LLVM.terminator(c.blocks[b])
        t isa LLVM.RetInst && return seq(items..., Return())
        t isa LLVM.BrInst || error("unexpected terminator $(strip(string(t)))")
        s = c.succ[b]
        if length(s) == 1
            push!(items, Moves(b, s[1]))
            b = s[1]
            continue
        end
        m = pdom[b]
        arm(t) = seq(Moves(b, t), walk(c, pdom, t, m, loops))
        push!(items, If(b, arm(s[1]), arm(s[2])))
        # the arms returned, or left the innermost loop
        (m > length(c.blocks) || (!isempty(loops) && !inloop(c, m, loops[end][1]))) && return Seq(items)
        b = m
    end
end
