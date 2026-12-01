# Control-flow analysis of the entry function: blocks by index (1 = entry), reverse postorder,
# dominators and post-dominators, natural loops. FixIrreducible has run: the graph is reducible.

struct CFG
    blocks::Vector{LLVM.BasicBlock}
    index::Dict{LLVM.BasicBlock,Int}
    succ::Vector{Vector{Int}}
    rpo::Vector{Int}                   # reverse postorder number
    idom::Vector{Int}                  # immediate dominator, the entry's is itself
    loop::Vector{Int}                  # header of the innermost loop containing the block, or 0
    parentloop::Dict{Int,Int}          # header => header of the enclosing loop, or 0
end

function CFG(fn::LLVM.Function)
    blocks = collect(LLVM.blocks(fn))
    index = Dict(b => k for (k, b) in enumerate(blocks))
    n = length(blocks)
    succ = [[index[s] for s in LLVM.successors(LLVM.terminator(b))] for b in blocks]
    order = postorder(succ, 1)
    length(order) == n || error("unreachable blocks in the entry function")
    rpo = zeros(Int, n)
    for (k, b) in enumerate(reverse(order))
        rpo[b] = k
    end
    idom = dominators(succ, rpo, 1)
    pred = [Int[] for _ in 1:n]
    for b in 1:n, s in succ[b]
        push!(pred[s], b)
    end
    # natural loops, outermost first, so that the innermost loop is assigned last
    bodies = Dict{Int,Set{Int}}()
    for b in 1:n, s in succ[b]
        rpo[s] <= rpo[b] || continue
        dominates(idom, s, b) || error("irreducible control flow after FixIrreducible")
        body = get!(bodies, s, Set([s]))
        work = [b]
        while !isempty(work)
            x = pop!(work)
            x in body && continue
            push!(body, x)
            append!(work, pred[x])
        end
    end
    loop = zeros(Int, n)
    parentloop = Dict{Int,Int}()
    for h in sort!(collect(keys(bodies)); by = h -> length(bodies[h]), rev = true)
        parentloop[h] = loop[h]
        foreach(b -> loop[b] = h, bodies[h])
    end
    CFG(blocks, index, succ, rpo, idom, loop, parentloop)
end

function postorder(succ, root)
    order = Int[]
    seen = falses(length(succ))
    stack = [(root, 1)]
    seen[root] = true
    while !isempty(stack)
        b, k = stack[end]
        if k <= length(succ[b])
            stack[end] = (b, k + 1)
            s = succ[b][k]
            seen[s] || (seen[s] = true; push!(stack, (s, 1)))
        else
            pop!(stack)
            push!(order, b)
        end
    end
    order
end

# Cooper, Harvey, Kennedy: "A simple, fast dominance algorithm"; `rpo` numbers the nodes
# reachable from `root`
function dominators(succ, rpo, root)
    n = length(succ)
    pred = [Int[] for _ in 1:n]
    for b in 1:n, s in succ[b]
        push!(pred[s], b)
    end
    idom = zeros(Int, n)
    idom[root] = root
    function intersect(a, b)
        while a != b
            while rpo[a] > rpo[b]; a = idom[a]; end
            while rpo[b] > rpo[a]; b = idom[b]; end
        end
        a
    end
    byrpo = filter(b -> rpo[b] != 0, sortperm(rpo))
    changed = true
    while changed
        changed = false
        for b in byrpo
            b == root && continue
            ps = filter(p -> idom[p] != 0, pred[b])
            d = foldl(intersect, ps)
            d != idom[b] && (idom[b] = d; changed = true)
        end
    end
    idom
end

function dominates(idom, a, b)
    while b != a
        b == idom[b] && return false
        b = idom[b]
    end
    true
end

"""Immediate post-dominators: dominators of the reversed graph, from a virtual exit after the returns."""
function ipostdominators(c::CFG)
    n = length(c.blocks)
    rsucc = [Int[] for _ in 1:n+1]
    for b in 1:n
        foreach(s -> push!(rsucc[s], b), c.succ[b])
        isempty(c.succ[b]) && push!(rsucc[n+1], b)
    end
    order = postorder(rsucc, n + 1)
    length(order) == n + 1 || error("an infinite loop: a block from which no path returns")
    rpo = zeros(Int, n + 1)
    for (k, b) in enumerate(reverse(order))
        rpo[b] = k
    end
    dominators(rsucc, rpo, n + 1)
end

isheader(c::CFG, b) = haskey(c.parentloop, b)
inloop(c::CFG, b, h) = (l = c.loop[b]; while l != 0 && l != h; l = c.parentloop[l]; end; l == h)
