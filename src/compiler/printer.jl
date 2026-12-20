# The structured code as statements.
#
# A value is a constant (WGSL's `let`) where it is defined if that scope encloses all its uses;
# otherwise, and for phis, it is a function-scope variable, assigned where the value is defined
# (a phi on each edge into its block). The scopes are known from a first pass over the code, which
# prints nothing.

mutable struct Printer
    E::Emitter
    cfg::CFG
    dry::Bool                       # the pass recording scopes
    scope::Int
    scopeparent::Vector{Int}
    blockscope::Dict{Int,Int}
    condscope::Dict{Int,Int}
    edgescopes::Dict{Tuple{Int,Int},Vector{Int}}
    temporaries::Int
end
Printer(E, cfg) = Printer(E, cfg, false, 1, [0], Dict(), Dict(), Dict(), 0)

say!(P::Printer, s::AbstractString) = P.dry || line!(P.E, s)

"""The statements of `n` in a new scope nested one level deeper, as text."""
function nested(P::Printer, n::Node, looptail::Bool)
    E = P.E
    outer = E.out
    E.out = IOBuffer()
    E.depth += 1
    E.maxdepth = max(E.maxdepth, E.depth)
    push!(P.scopeparent, P.scope)
    scope, P.scope = P.scope, length(P.scopeparent)
    pr!(P, n, looptail)
    P.scope = scope
    E.depth -= 1
    text = String(take!(E.out))
    E.out = outer
    text
end

function enclose!(E::Emitter, head::String, text::String; close = true)
    line!(E, head)
    print(E.out, text)
    close && line!(E, "}")
end

# `looptail`: the node ends the body of the innermost loop, so falling through is a `continue`

pr!(P::Printer, n::Seq, looptail::Bool) =
    foreach(((k, x),) -> pr!(P, x, looptail && k == length(n.items)), enumerate(n.items))

function pr!(P::Printer, n::If, looptail::Bool)
    P.condscope[n.block] = P.scope
    c = ex(P.E, LLVM.condition(LLVM.terminator(P.cfg.blocks[n.block])))
    then, otherwise = nested(P, n.then, looptail), nested(P, n.otherwise, looptail)
    P.dry && return
    # an arm that prints nothing is left out
    isempty(then) && isempty(otherwise) && return
    isempty(then) && return enclose!(P.E, "if (!$c) {", otherwise)
    enclose!(P.E, "if ($c) {", then; close = isempty(otherwise))
    isempty(otherwise) || enclose!(P.E, "} else {", otherwise)
end

function pr!(P::Printer, n::Loop, ::Bool)
    body = nested(P, n.body, true)
    P.dry || enclose!(P.E, loophead(P.E), body)
end

pr!(P::Printer, ::Break, ::Bool) = say!(P, "break;")
pr!(P::Printer, ::Continue, looptail::Bool) = looptail || say!(P, "continue;")
pr!(P::Printer, ::Return, ::Bool) = say!(P, returnstatement(P.E))

function pr!(P::Printer, n::Code, ::Bool)
    P.blockscope[n.block] = P.scope
    P.dry && return
    for inst in LLVM.instructions(P.cfg.blocks[n.block])
        (inst isa LLVM.PHIInst || LLVM.isterminator(inst)) && continue
        P.E.inst = inst
        emit!(P.E, inst)
    end
    P.E.inst = nothing
end

function pr!(P::Printer, n::Moves, ::Bool)
    push!(get!(P.edgescopes, (n.from, n.to), Int[]), P.scope)
    P.dry && return
    E = P.E
    from = P.cfg.blocks[n.from]
    moves = @NamedTuple{dst::String, src::String, type::LLVM.LLVMType}[]
    for phi in LLVM.instructions(P.cfg.blocks[n.to])
        phi isa LLVM.PHIInst || break
        E.inst = phi
        v = only(unique(v for (v, b) in LLVM.incoming(phi) if b == from))
        push!(moves, (; dst = E.names[phi], src = ex(E, v), type = LLVM.value_type(phi)))
    end
    E.inst = nothing
    # a parallel copy: a source that is a phi assigned here is read before the assignments
    targets = Set(m.dst for m in moves)
    renamed = Dict{String,String}()
    for (; src, type) in moves
        if src in targets && !haskey(renamed, src)
            t = "t$(P.temporaries += 1)"
            line!(E, definition(E, t, type, src))
            renamed[src] = t
        end
    end
    for (; dst, src) in moves
        dst == src || line!(E, "$dst = $(get(renamed, src, src));")
    end
end

# ---- constant or variable ----

within(P::Printer, scope::Int, outer::Int) = (while scope != 0 && scope != outer; scope = P.scopeparent[scope]; end; scope == outer)

"""The scopes where the value of `inst` is used."""
function usescopes(P::Printer, inst::LLVM.Instruction)
    index = P.cfg.index
    scopes = Int[]
    for use in LLVM.uses(inst)
        user = LLVM.user(use)
        if user isa LLVM.PHIInst
            for (v, b) in LLVM.incoming(user)
                v == inst && append!(scopes, P.edgescopes[(index[b], index[LLVM.parent(user)])])
            end
        elseif LLVM.isterminator(user)
            push!(scopes, P.condscope[index[LLVM.parent(user)]])
        else
            push!(scopes, P.blockscope[index[LLVM.parent(user)]])
        end
    end
    scopes
end

function choosevars!(P::Printer)
    for (k, bb) in enumerate(P.cfg.blocks), inst in LLVM.instructions(bb)
        haskey(P.E.names, inst) && !(inst isa LLVM.PHIInst) || continue
        def = P.blockscope[k]
        all(s -> within(P, s, def), usescopes(P, inst)) || push!(P.E.vars, inst)
    end
end

"""Print the function body of `tree` into `E.out`."""
function printbody!(E::Emitter, cfg::CFG, tree::Node)
    P = Printer(E, cfg)
    P.dry = true
    pr!(P, tree, false)
    choosevars!(P)
    P.dry = false
    pr!(P, tree, false)
end
