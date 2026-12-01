# LLVM instructions (other than phis and terminators) as WGSL statements.

const API = LLVM.API

operands(inst) = collect(LLVM.operands(inst))

emit!(E::Emitter, inst::LLVM.Instruction) = unsupported(E, "the LLVM instruction `$(strip(string(inst)))`")

# ---- integers: an iN of N <= 32 is a u32, of 32 < N <= 64 a vec2<u32> (low, high), both
# holding the zero-extended value; signed operations sign-extend to an i32, or to 64 bits ----

mask(w) = u32lit(UInt64(1) << w - 1)
"""`e`, an iN (N <= 32), sign-extended to an `i32`."""
signed(e, w) = w == 32 ? "bitcast<i32>($e)" : "(bitcast<i32>(($e) << $(32 - w)u) >> $(32 - w)u)"
"""`e` cut to its width `w` <= 32."""
canonical(e, w) = w == 32 ? e : "(($e) & $(mask(w)))"
"""`e`, an iN (32 < N <= 64), sign-extended to 64 bits."""
signed64(e, w) = w == 64 ? e : "vec2<u32>(($e).x, bitcast<u32>(bitcast<i32>(($e).y << $(64 - w)u) >> $(64 - w)u))"
"""`e` cut to its width 32 < `w` <= 64."""
canonical64(e, w) = w == 64 ? e : "vec2<u32>(($e).x, ($e).y & $(mask(w - 32)))"

const IntBinary = Union{LLVM.AddInst,LLVM.SubInst,LLVM.MulInst,LLVM.AndInst,LLVM.OrInst,LLVM.XorInst,
                        LLVM.ShlInst,LLVM.LShrInst,LLVM.AShrInst,LLVM.UDivInst,LLVM.SDivInst,
                        LLVM.URemInst,LLVM.SRemInst}

wgslop(::LLVM.AddInst) = "+"
wgslop(::LLVM.SubInst) = "-"
wgslop(::LLVM.MulInst) = "*"
wgslop(::LLVM.AndInst) = "&"
wgslop(::LLVM.OrInst) = "|"
wgslop(::LLVM.XorInst) = "^"
wgslop(::Union{LLVM.UDivInst,LLVM.SDivInst}) = "/"
wgslop(::Union{LLVM.URemInst,LLVM.SRemInst}) = "%"
wgslop(::Union{LLVM.LShrInst,LLVM.AShrInst}) = ">>"
wgslop(::LLVM.ShlInst) = "<<"

helper64(::LLVM.AddInst) = :jl_i64_add
helper64(::LLVM.SubInst) = :jl_i64_sub
helper64(::LLVM.MulInst) = :jl_i64_mul
helper64(::LLVM.ShlInst) = :jl_i64_shl
helper64(::LLVM.LShrInst) = :jl_i64_lshr
helper64(::LLVM.AShrInst) = :jl_i64_ashr
helper64(::LLVM.UDivInst) = :jl_i64_udiv
helper64(::LLVM.SDivInst) = :jl_i64_sdiv
helper64(::LLVM.URemInst) = :jl_i64_urem
helper64(::LLVM.SRemInst) = :jl_i64_srem

const Shift = Union{LLVM.ShlInst,LLVM.LShrInst,LLVM.AShrInst}
const Division = Union{LLVM.UDivInst,LLVM.SDivInst,LLVM.URemInst,LLVM.SRemInst}

function emit!(E::Emitter, inst::IntBinary)
    av, bv = operands(inst)
    t = LLVM.value_type(inst)
    w = intwidth(E, t)
    # poison in LLVM, where WGSL's constant evaluation would reject the shader
    if (inst isa Shift && bv isa LLVM.ConstantInt && convert(UInt64, bv) >= w) ||
       (inst isa Division && bv isa LLVM.ConstantInt && iszero(convert(UInt64, bv)))
        return def!(E, inst, zerovalue(E, t))
    end
    a, b = ex(E, av), ex(E, bv)
    def!(E, inst, w == 1 ? boolop(E, inst, a, b) : w > 32 ? wideop(E, inst, a, b, w) : intop(inst, a, b, w))
end

boolop(E, ::LLVM.AndInst, a, b) = "($a & $b)"
boolop(E, ::LLVM.MulInst, a, b) = "($a & $b)"
boolop(E, ::LLVM.OrInst, a, b) = "($a | $b)"
boolop(E, ::Union{LLVM.XorInst,LLVM.AddInst,LLVM.SubInst}, a, b) = "($a != $b)"
boolop(E, inst, a, b) = unsupported(E, "the LLVM instruction `$(strip(string(inst)))` on i1")

helper!(E, f::Symbol, args...) = (push!(E.helpers, f); "$f($(join(args, ", ")))")

wideop(E, inst::Union{LLVM.AndInst,LLVM.OrInst,LLVM.XorInst}, a, b, w) = "($a $(wgslop(inst)) $b)"
wideop(E, inst::LLVM.LShrInst, a, b, w) = helper!(E, helper64(inst), a, "$b.x")
wideop(E, inst::Union{LLVM.UDivInst,LLVM.URemInst}, a, b, w) = helper!(E, helper64(inst), a, b)
wideop(E, inst::LLVM.ShlInst, a, b, w) = canonical64(helper!(E, helper64(inst), a, "$b.x"), w)
wideop(E, inst::Union{LLVM.AddInst,LLVM.SubInst,LLVM.MulInst}, a, b, w) = canonical64(helper!(E, helper64(inst), a, b), w)
wideop(E, inst::LLVM.AShrInst, a, b, w) = canonical64(helper!(E, helper64(inst), signed64(a, w), "$b.x"), w)
wideop(E, inst::Union{LLVM.SDivInst,LLVM.SRemInst}, a, b, w) =
    canonical64(helper!(E, helper64(inst), signed64(a, w), signed64(b, w)), w)

intop(inst::Union{LLVM.AddInst,LLVM.SubInst,LLVM.MulInst,LLVM.ShlInst}, a, b, w) = canonical("$a $(wgslop(inst)) $b", w)
intop(inst::Union{LLVM.AndInst,LLVM.OrInst,LLVM.XorInst,LLVM.LShrInst,LLVM.UDivInst,LLVM.URemInst}, a, b, w) =
    "($a $(wgslop(inst)) $b)"
intop(inst::LLVM.AShrInst, a, b, w) = canonical("bitcast<u32>($(signed(a, w)) >> $b)", w)
intop(inst::Union{LLVM.SDivInst,LLVM.SRemInst}, a, b, w) =
    canonical("bitcast<u32>($(signed(a, w)) $(wgslop(inst)) $(signed(b, w)))", w)

issignedpredicate(p) = p in (API.LLVMIntSLT, API.LLVMIntSLE, API.LLVMIntSGT, API.LLVMIntSGE)

"""WGSL comparison of the integers `a` and `b` of width `w` by predicate `p`."""
function intcompare(E, p, a, b, w)
    P = API
    op = p == P.LLVMIntEQ ? "==" : p == P.LLVMIntNE ? "!=" :
         p in (P.LLVMIntULT, P.LLVMIntSLT) ? "<" : p in (P.LLVMIntULE, P.LLVMIntSLE) ? "<=" :
         p in (P.LLVMIntUGT, P.LLVMIntSGT) ? ">" : ">="
    if w > 32
        p == P.LLVMIntEQ && return "all($a == $b)"
        p == P.LLVMIntNE && return "any($a != $b)"
        f, x, y = issignedpredicate(p) ? (:jl_i64_slt, signed64(a, w), signed64(b, w)) : (:jl_i64_ult, a, b)
        op == "<" && return helper!(E, f, x, y)
        op == ">" && return helper!(E, f, y, x)
        op == "<=" && return "!" * helper!(E, f, y, x)
        return "!" * helper!(E, f, x, y)
    elseif w == 1
        # as i1, true is 1 unsigned and -1 signed
        p in (P.LLVMIntEQ, P.LLVMIntNE) && return "($a $op $b)"
        conv(e) = issignedpredicate(p) ? "select(0i, -1i, $e)" : "select(0u, 1u, $e)"
        return "($(conv(a)) $op $(conv(b)))"
    end
    issignedpredicate(p) ? "($(signed(a, w)) $op $(signed(b, w)))" : "($a $op $b)"
end

function emit!(E::Emitter, inst::LLVM.ICmpInst)
    av, bv = operands(inst)
    def!(E, inst, intcompare(E, LLVM.predicate(inst), ex(E, av), ex(E, bv), intwidth(E, LLVM.value_type(av))))
end

# ---- floating point ----

const FloatBinary = Union{LLVM.FAddInst,LLVM.FSubInst,LLVM.FMulInst,LLVM.FDivInst,LLVM.FRemInst}
wgslop(::LLVM.FAddInst) = "+"
wgslop(::LLVM.FSubInst) = "-"
wgslop(::LLVM.FMulInst) = "*"
wgslop(::LLVM.FDivInst) = "/"
wgslop(::LLVM.FRemInst) = "%"

function emit!(E::Emitter, inst::FloatBinary)
    wgsltype(E, LLVM.value_type(inst))
    a, b = map(v -> ex(E, v), operands(inst))
    def!(E, inst, "($a $(wgslop(inst)) $b)")
end
emit!(E::Emitter, inst::LLVM.FNegInst) = (wgsltype(E, LLVM.value_type(inst)); def!(E, inst, "(-$(ex(E, operands(inst)[1])))"))

# Ordered comparisons are WGSL's. Unordered ones are true for NaNs, which WGSL compilers may assume
# away, so their NaN-ness is tested on the bits.
function emit!(E::Emitter, inst::LLVM.FCmpInst)
    av, bv = operands(inst)
    wgsltype(E, LLVM.value_type(av))
    a, b = ex(E, av), ex(E, bv)
    P = API
    p = LLVM.predicate(inst)
    p == P.LLVMRealPredicateFalse && return def!(E, inst, "false")
    p == P.LLVMRealPredicateTrue && return def!(E, inst, "true")
    op = p in (P.LLVMRealOEQ, P.LLVMRealUEQ) ? "==" : p in (P.LLVMRealONE, P.LLVMRealUNE) ? "!=" :
         p in (P.LLVMRealOLT, P.LLVMRealULT) ? "<" : p in (P.LLVMRealOLE, P.LLVMRealULE) ? "<=" :
         p in (P.LLVMRealOGT, P.LLVMRealUGT) ? ">" : ">="
    p in (P.LLVMRealOEQ, P.LLVMRealONE, P.LLVMRealOLT, P.LLVMRealOLE, P.LLVMRealOGT, P.LLVMRealOGE) &&
        return def!(E, inst, "($a $op $b)")
    nans = String[]
    for (v, e) in ((av, a), (bv, b))
        v isa LLVM.ConstantFP && !isnan(LLVM.API.LLVMConstRealGetDouble(v, Ref{LLVM.API.LLVMBool}())) && continue
        push!(nans, helper!(E, :jl_isnan, e))
    end
    anynan = isempty(nans) ? "false" : join(nans, " || ")
    p == P.LLVMRealORD && return def!(E, inst, "!($anynan)")
    p == P.LLVMRealUNO && return def!(E, inst, "($anynan)")
    def!(E, inst, isempty(nans) ? "($a $op $b)" : "(($anynan) || ($a $op $b))")
end

# ---- conversions ----

function emit!(E::Emitter, inst::Union{LLVM.TruncInst,LLVM.ZExtInst,LLVM.SExtInst})
    v = operands(inst)[1]
    sw, tw = intwidth(E, LLVM.value_type(v)), intwidth(E, LLVM.value_type(inst))
    def!(E, inst, intcast(inst, ex(E, v), sw, tw))
end
function intcast(::LLVM.TruncInst, a, sw, tw)
    tw > 32 && return canonical64(a, tw)
    low = sw > 32 ? "$a.x" : a
    tw == 1 ? "(($low & 1u) != 0u)" : canonical(low, tw)
end
function intcast(::LLVM.ZExtInst, a, sw, tw)
    sw > 32 && return a
    u = sw == 1 ? "select(0u, 1u, $a)" : a
    tw > 32 ? "vec2<u32>($u, 0u)" : u
end
function intcast(::LLVM.SExtInst, a, sw, tw)
    sw > 32 && return canonical64(signed64(a, sw), tw)
    s = sw == 1 ? "select(0u, 0xffffffffu, $a)" : sw == 32 ? a : "bitcast<u32>($(signed(a, sw)))"
    tw > 32 ? canonical64("vec2<u32>($s, select(0u, 0xffffffffu, bitcast<i32>($s) < 0i))", tw) : canonical(s, tw)
end

function emit!(E::Emitter, inst::Union{LLVM.FPToSIInst,LLVM.FPToUIInst})
    v = operands(inst)[1]
    wgsltype(E, LLVM.value_type(v))
    a = ex(E, v)
    tw = intwidth(E, LLVM.value_type(inst))
    issigned = inst isa LLVM.FPToSIInst
    tw > 32 && return def!(E, inst, canonical64(helper!(E, issigned ? :jl_f32_to_i64 : :jl_f32_to_u64, a), tw))
    tw == 1 && return def!(E, inst, "($a != 0.0f)")
    def!(E, inst, canonical(issigned ? "bitcast<u32>(i32($a))" : "u32($a)", tw))
end

function emit!(E::Emitter, inst::Union{LLVM.SIToFPInst,LLVM.UIToFPInst})
    v = operands(inst)[1]
    wgsltype(E, LLVM.value_type(inst))
    a = ex(E, v)
    sw = intwidth(E, LLVM.value_type(v))
    issigned = inst isa LLVM.SIToFPInst
    sw == 1 && return def!(E, inst, issigned ? "select(0.0f, -1.0f, $a)" : "select(0.0f, 1.0f, $a)")
    # below 25 bits every value is exact
    sw <= 24 && return def!(E, inst, issigned ? "f32($(signed(a, sw)))" : "f32($a)")
    sw > 32 && return def!(E, inst, issigned ? helper!(E, :jl_i64_to_f32, signed64(a, sw)) : helper!(E, :jl_u64_to_f32, a))
    def!(E, inst, issigned ? helper!(E, :jl_i32_to_f32, sw == 32 ? a : "bitcast<u32>($(signed(a, sw)))") :
                             helper!(E, :jl_u32_to_f32, a))
end

emit!(E::Emitter, inst::Union{LLVM.FPExtInst,LLVM.FPTruncInst}) =
    (wgsltype(E, LLVM.value_type(inst)); wgsltype(E, LLVM.value_type(operands(inst)[1])); unsupported(E, "floating-point conversion"))

function emit!(E::Emitter, inst::LLVM.BitCastInst)
    v = operands(inst)[1]
    S, T = LLVM.value_type(v), LLVM.value_type(inst)
    s, t = wgsltype(E, S), wgsltype(E, T)
    a = ex(E, v)
    s == t && return def!(E, inst, a)
    (s, t) in (("u32", "f32"), ("f32", "u32")) && isint(S isa LLVM.IntegerType ? S : T, 32) &&
        return def!(E, inst, "bitcast<$t>($a)")
    unsupported(E, "the bitcast `$(strip(string(inst)))`")
end
emit!(E::Emitter, inst::LLVM.AddrSpaceCastInst) = def!(E, inst, ex(E, operands(inst)[1]))
emit!(E::Emitter, inst::LLVM.FreezeInst) = def!(E, inst, ex(E, operands(inst)[1]))
function emit!(E::Emitter, inst::LLVM.PtrToIntInst)
    stackroot(E, operands(inst)[1])
    tw = intwidth(E, LLVM.value_type(inst))
    a = ex(E, operands(inst)[1])
    def!(E, inst, tw > 32 ? "vec2<u32>($a, 0u)" : canonical(a, tw))
end
emit!(E::Emitter, inst::LLVM.IntToPtrInst) =
    unsupported(E, "an integer converted to a pointer (`Ptr` in device code): only stack memory has pointers")

# ---- aggregates ----

"""WGSL access path of the indices `idxs` into a value of type `t`, and the type it reaches."""
function access(t::LLVM.LLVMType, idxs)
    path = ""
    for i in idxs
        if t isa LLVM.StructType
            path *= ".m$i"
            t = LLVM.elements(t)[i + 1]
        else
            path *= "[$i]"
            t = LLVM.element_type(t)
        end
    end
    path, t
end
indices(inst) = [Int(unsafe_load(API.LLVMGetIndices(inst), k)) for k in 1:API.LLVMGetNumIndices(inst)]

function emit!(E::Emitter, inst::LLVM.ExtractValueInst)
    agg = operands(inst)[1]
    path, _ = access(LLVM.value_type(agg), indices(inst))
    def!(E, inst, ex(E, agg) * path)
end

"""`base` (of type `t`) with its element at `idxs` replaced by `v`, as a constructor."""
function replaced(E::Emitter, t::LLVM.LLVMType, base::String, idxs, v::String)
    isempty(idxs) && return v
    n = t isa LLVM.StructType ? length(LLVM.elements(t)) : LLVM.array_length(t)
    parts = map(0:n-1) do k
        path, et = access(t, (k,))
        k == idxs[1] ? replaced(E, et, base * path, idxs[2:end], v) : base * path
    end
    "$(wgsltype(E, t))($(join(parts, ", ")))"
end
function emit!(E::Emitter, inst::LLVM.InsertValueInst)
    agg, v = operands(inst)
    def!(E, inst, replaced(E, LLVM.value_type(inst), ex(E, agg), indices(inst), ex(E, v)))
end

"""`select`, element by element for aggregates, which WGSL's `select` does not take."""
function selected(E::Emitter, t::LLVM.LLVMType, c::String, a::String, b::String)
    t isa Union{LLVM.StructType,LLVM.ArrayType} || return "select($b, $a, $c)"
    n = t isa LLVM.StructType ? length(LLVM.elements(t)) : LLVM.array_length(t)
    parts = map(0:n-1) do k
        path, et = access(t, (k,))
        selected(E, et, c, a * path, b * path)
    end
    "$(wgsltype(E, t))($(join(parts, ", ")))"
end
function emit!(E::Emitter, inst::LLVM.SelectInst)
    c, a, b = map(v -> ex(E, v), operands(inst))
    def!(E, inst, selected(E, LLVM.value_type(inst), c, a, b))
end

# ---- stack memory: allocas in one array of words, `stk`, a pointer is a byte offset ----

"""Check that pointer `v` points into the stack, as every pointer of a kernel must."""
function stackroot(E::Emitter, v::LLVM.Value, seen = Set{LLVM.Value}())
    v in seen && return
    push!(seen, v)
    if v isa Union{LLVM.AllocaInst,LLVM.PointerNull,LLVM.UndefValue,LLVM.PoisonValue}
        return
    elseif v isa Union{LLVM.GetElementPtrInst,LLVM.BitCastInst,LLVM.AddrSpaceCastInst,LLVM.FreezeInst}
        return stackroot(E, operands(v)[1], seen)
    elseif v isa LLVM.PHIInst
        return foreach(((x, _),) -> stackroot(E, x, seen), LLVM.incoming(v))
    elseif v isa LLVM.SelectInst
        return foreach(x -> stackroot(E, x, seen), operands(v)[2:3])
    elseif v isa LLVM.GlobalVariable
        ex(E, v)
    elseif v isa LLVM.ConstantExpr
        unsupported(E, "a pointer into host memory: a global object (e.g. a lookup table) that the code refers to by its address")
    end
    unsupported(E, "a pointer that does not point into the stack: $(strip(string(v)))")
end

emit!(E::Emitter, inst::LLVM.AllocaInst) = def!(E, inst, u32lit(E.allocas[inst]))

function emit!(E::Emitter, inst::LLVM.GetElementPtrInst)
    ops = operands(inst)
    terms = String[ex(E, ops[1])]
    t = LLVM.source_element_type(inst)
    offset = 0
    for (k, idx) in enumerate(ops[2:end])
        if t isa LLVM.StructType && k > 1
            i = convert(Int, idx)
            offset += Int(LLVM.offsetof(E.dl, t, i))
            t = LLVM.elements(t)[i + 1]
        else
            k > 1 && (t = LLVM.element_type(t))
            size = Int(LLVM.abi_size(E.dl, t))
            if idx isa LLVM.ConstantInt
                offset += convert(Int, idx) * size
            else
                i = intwidth(E, LLVM.value_type(idx)) > 32 ? "$(ex(E, idx)).x" : ex(E, idx)
                push!(terms, size == 1 ? i : "$i * $(u32lit(size))")
            end
        end
    end
    offset == 0 || push!(terms, u32lit(offset))
    def!(E, inst, "(" * join(terms, " + ") * ")")
end

"""The constant byte offset of stack pointer `v`, or `nothing` if it is computed at run time."""
function constoffset(E::Emitter, v::LLVM.Value)
    v isa LLVM.AllocaInst && return E.allocas[v]
    if v isa LLVM.GetElementPtrInst
        base = constoffset(E, operands(v)[1])
        base === nothing && return nothing
        t = LLVM.source_element_type(v)
        offset = base
        for (k, idx) in enumerate(operands(v)[2:end])
            idx isa LLVM.ConstantInt || return nothing
            i = convert(Int, idx)
            if t isa LLVM.StructType && k > 1
                offset += Int(LLVM.offsetof(E.dl, t, i))
                t = LLVM.elements(t)[i + 1]
            else
                k > 1 && (t = LLVM.element_type(t))
                offset += i * Int(LLVM.abi_size(E.dl, t))
            end
        end
        return offset
    end
    v isa Union{LLVM.BitCastInst,LLVM.AddrSpaceCastInst,LLVM.FreezeInst} && return constoffset(E, operands(v)[1])
    return nothing
end

"""A stack address: the pointer expression and its constant offset (if known), plus `delta` bytes."""
struct StackAddress
    expr::String
    offset::Union{Nothing,Int}
end
StackAddress(E::Emitter, p::LLVM.Value) = (stackroot(E, p); StackAddress(ex(E, p), constoffset(E, p)))
Base.:+(a::StackAddress, delta::Int) =
    delta == 0 ? a : StackAddress("($(a.expr) + $(u32lit(delta)))", a.offset === nothing ? nothing : a.offset + delta)
word(a::StackAddress) = a.offset === nothing ? "stk[($(a.expr)) >> 2u]" : "stk[$(a.offset ÷ 4)]"
shift(a::StackAddress) = a.offset === nothing ? "((($(a.expr)) & 3u) * 8u)" : u32lit(8 * (a.offset % 4))

elementtypes(t::LLVM.StructType) = collect(LLVM.elements(t))
elementtypes(t::LLVM.ArrayType) = fill(LLVM.element_type(t), LLVM.array_length(t))
elementoffsets(E, t::LLVM.StructType) = [Int(LLVM.offsetof(E.dl, t, k - 1)) for k in 1:length(LLVM.elements(t))]
elementoffsets(E, t::LLVM.ArrayType) = [(k - 1) * Int(LLVM.abi_size(E.dl, LLVM.element_type(t))) for k in 1:LLVM.array_length(t)]

function aligned(E::Emitter, a::StackAddress, align::Int, n::Int)
    (a.offset === nothing ? align >= 4 : a.offset % 4 == 0) ||
        unsupported(E, "a $n-byte stack access that is not aligned to 4 bytes")
end

"""WGSL expression of the value of type `t` at stack address `a`, aligned to `align`."""
function loadstack(E::Emitter, t::LLVM.LLVMType, a::StackAddress, align::Int)
    if t isa Union{LLVM.StructType,LLVM.ArrayType}
        parts = [loadstack(E, et, a + o, 1) for (et, o) in zip(elementtypes(t), elementoffsets(E, t))]
        return "$(wgsltype(E, t))($(join(parts, ", ")))"
    end
    n = Int(LLVM.storage_size(E.dl, t))
    if n >= 4
        aligned(E, a, align, n)
        t isa LLVM.FloatType && return "bitcast<f32>($(word(a)))"
        n == 4 && return word(a)
        n == 8 && t isa LLVM.IntegerType && return "vec2<u32>($(word(a)), $(word(a + 4)))"
        unsupported(E, "a stack load of $t")
    end
    bits = "(($(word(a)) >> $(shift(a))) & $(mask(8n)))"
    t isa LLVM.IntegerType || unsupported(E, "a stack load of $t")
    isint(t, 1) ? "(($bits & 1u) != 0u)" : canonical(bits, intwidth(E, t))
end

"""Store the WGSL value `v` of type `t` at stack address `a`, aligned to `align`."""
function storestack!(E::Emitter, t::LLVM.LLVMType, v::String, a::StackAddress, align::Int)
    if t isa Union{LLVM.StructType,LLVM.ArrayType}
        for (k, (et, o)) in enumerate(zip(elementtypes(t), elementoffsets(E, t)))
            path, _ = access(t, (k - 1,))
            storestack!(E, et, v * path, a + o, 1)
        end
        return
    end
    n = Int(LLVM.storage_size(E.dl, t))
    if n >= 4
        aligned(E, a, align, n)
        t isa LLVM.FloatType && return line!(E, "$(word(a)) = bitcast<u32>($v);")
        n == 4 && return line!(E, "$(word(a)) = $v;")
        n == 8 && t isa LLVM.IntegerType || unsupported(E, "a stack store of $t")
        line!(E, "$(word(a)) = $v.x;")
        return line!(E, "$(word(a + 4)) = $v.y;")
    end
    t isa LLVM.IntegerType || unsupported(E, "a stack store of $t")
    bits = isint(t, 1) ? "select(0u, 1u, $v)" : v
    w, s = word(a), shift(a)
    line!(E, "$w = ($w & ~($(mask(8n)) << $s)) | (($bits & $(mask(8n))) << $s);")
end

function emit!(E::Emitter, inst::LLVM.LoadInst)
    p = operands(inst)[1]
    def!(E, inst, loadstack(E, LLVM.value_type(inst), StackAddress(E, p), Int(LLVM.alignment(inst))))
end
function emit!(E::Emitter, inst::LLVM.StoreInst)
    v, p = operands(inst)
    storestack!(E, LLVM.value_type(v), ex(E, v), StackAddress(E, p), Int(LLVM.alignment(inst)))
end

function memoperation!(E::Emitter, name::String, args)
    len = args[3]
    len isa LLVM.ConstantInt || unsupported(E, "a memory copy or fill of run-time length")
    n = convert(Int, len)
    dest = StackAddress(E, args[1])
    i8 = LLVM.IntType(8)
    if name == "memset"
        args[2] isa LLVM.ConstantInt || unsupported(E, "a memory fill with a run-time value")
        byte = convert(Int, args[2]) & 0xff
        for k in 0:n-1
            storestack!(E, i8, u32lit(byte), dest + k, 1)
        end
    else
        src = StackAddress(E, args[2])
        wordwise = dest.offset !== nothing && src.offset !== nothing && dest.offset % 4 == 0 &&
                   src.offset % 4 == 0 && n % 4 == 0
        for k in (wordwise ? (0:4:n-1) : (0:n-1))
            wordwise ? line!(E, "$(word(dest + k)) = $(word(src + k));") :
                       storestack!(E, i8, loadstack(E, i8, src + k, 1), dest + k, 1)
        end
    end
end

# ---- calls: intrinsics of the device code and of LLVM ----

# LLVM intrinsics (base names) that are WGSL builtins, on f32
const BUILTINS = (fabs = "abs", sqrt = "sqrt", floor = "floor", ceil = "ceil", trunc = "trunc",
                  rint = "round", roundeven = "round", nearbyint = "round", sin = "sin", cos = "cos",
                  exp = "exp", exp2 = "exp2", log = "log", log2 = "log2", pow = "pow", fma = "fma",
                  fmuladd = "fma", minnum = "min", maxnum = "max")
# LLVM intrinsics without effects on the code
const IGNORED = Set(["lifetime.start", "lifetime.end", "assume", "experimental.noalias.scope.decl",
                     "dbg.declare", "dbg.value", "dbg.label", "invariant.start", "invariant.end",
                     "sideeffect", "donothing"])

function emit!(E::Emitter, inst::LLVM.CallInst)
    callee = LLVM.called_operand(inst)
    callee isa LLVM.Function || unsupported(E, "an indirect call")
    name = LLVM.name(callee)
    args = [a for a in LLVM.arguments(inst) if !(a isa LLVM.MetadataAsValue)]
    if !LLVM.isdeclaration(callee)
        unsupported(E, "a call of $name, which could not be inlined (recursion?)")
    elseif startswith(name, "_wgsl_")
        return intrinsic!(E, inst, Symbol(name[7:end]), map(x -> ex(E, x), args))
    elseif !LLVM.isintrinsic(callee)
        unsupported(E, "a call of the external function $name")
    end
    base = LLVM.name(LLVM.Intrinsic(callee))[6:end]   # without "llvm."
    base in IGNORED && return
    base in ("memcpy", "memmove", "memset") && return memoperation!(E, base, args)
    a = map(x -> ex(E, x), args)
    t = LLVM.value_type(inst)
    if haskey(BUILTINS, Symbol(base))
        t isa LLVM.FloatType || (wgsltype(E, t); unsupported(E, "$name: only Float32 is supported"))
        return def!(E, inst, "$(BUILTINS[Symbol(base)])($(join(a, ", ")))")
    end
    llvmintrinsic!(E, inst, Val(Symbol(base)), t, a)
end

function intrinsic!(E::Emitter, inst, name::Symbol, a)
    name === :heap_load && return def!(E, inst, "heap[$(a[1])]")
    name === :heap_store && return line!(E, "heap[$(a[1])] = $(a[2]);")
    name === :raise_error && return line!(E, "heap[0] = 1u;")
    name === :arg_load && return def!(E, inst, "args[$(a[1])]")
    name === :global_id && return def!(E, inst, "gid[$(a[1])]")
    name === :num_workgroups && return def!(E, inst, "nwg[$(a[1])]")
    name === :fn_ldexp && return def!(E, inst, "ldexp($(a[1]), bitcast<i32>($(a[2])))")
    name === :fn_frexp_exp && return def!(E, inst, "bitcast<u32>(frexp($(a[1])).exp)")
    s = string(name)
    if startswith(s, "fn_")
        f, members... = split(s[4:end], '_')
        return def!(E, inst, "$f($(join(a, ", ")))" * join(".$m" for m in members))
    end
    unsupported(E, "the unknown intrinsic _wgsl_$name")
end

llvmintrinsic!(E, inst, ::Val{name}, t, a) where {name} =
    unsupported(E, "the LLVM intrinsic $(LLVM.name(LLVM.called_operand(inst)))")

# WGSL's min and max, as Base's min and max become
function llvmintrinsic!(E, inst, v::Union{Val{:minimum},Val{:maximum}}, t, a)
    t isa LLVM.FloatType || wgsltype(E, t)
    def!(E, inst, "$(v isa Val{:minimum} ? "min" : "max")($(a[1]), $(a[2]))")
end
function llvmintrinsic!(E, inst, ::Val{Symbol("is.fpclass")}, t, a)
    wgsltype(E, LLVM.value_type(operands(inst)[1]))
    push!(E.helpers, :jl_fpclass)
    def!(E, inst, "((jl_fpclass($(a[1])) & $(a[2])) != 0u)")
end
function llvmintrinsic!(E, inst, ::Val{:round}, t, a)
    t isa LLVM.FloatType || wgsltype(E, t)
    push!(E.helpers, :jl_round)
    def!(E, inst, "jl_round($(a[1]))")
end
function llvmintrinsic!(E, inst, ::Val{:copysign}, t, a)
    t isa LLVM.FloatType || wgsltype(E, t)
    def!(E, inst, "bitcast<f32>((bitcast<u32>($(a[1])) & 0x7fffffffu) | (bitcast<u32>($(a[2])) & 0x80000000u))")
end

function llvmintrinsic!(E, inst, v::Union{Val{:umax},Val{:umin},Val{:smax},Val{:smin}}, t, a)
    name = typeof(v).parameters[1]
    w = intwidth(E, t)
    ismax, issigned = name in (:umax, :smax), name in (:smax, :smin)
    x, y = a
    if w > 32
        less = issigned ? helper!(E, :jl_i64_slt, signed64(x, w), signed64(y, w)) : helper!(E, :jl_i64_ult, x, y)
        return def!(E, inst, ismax ? "select($x, $y, $less)" : "select($y, $x, $less)")
    end
    w == 1 && return def!(E, inst, (ismax ⊻ issigned) ? "($x | $y)" : "($x & $y)")
    f = ismax ? "max" : "min"
    issigned || return def!(E, inst, "$f($x, $y)")
    def!(E, inst, canonical("bitcast<u32>($f($(signed(x, w)), $(signed(y, w))))", w))
end

# not WGSL's `abs`: compilers assume its result is not negative, which it is for the minimum
function llvmintrinsic!(E, inst, ::Val{:abs}, t, a)
    w = intwidth(E, t)
    w > 32 && return def!(E, inst, canonical64(helper!(E, :jl_i64_abs, signed64(a[1], w)), w))
    s = signed(a[1], w)
    def!(E, inst, canonical("select(bitcast<u32>($s), 0u - bitcast<u32>($s), $s < 0i)", w))
end

# the bits of an integer narrower than its word count as if the word's high bits were cut off
const BITCOUNTS = (ctpop = "countOneBits", ctlz = "countLeadingZeros", cttz = "countTrailingZeros")
function llvmintrinsic!(E, inst, v::Union{Val{:ctpop},Val{:ctlz},Val{:cttz}}, t, a)
    name = typeof(v).parameters[1]
    w = intwidth(E, t)
    w == 1 && unsupported(E, "$name on i1")
    x = a[1]
    if w > 32
        name === :ctpop && return def!(E, inst, helper!(E, :jl_i64_ctpop, x))
        name === :ctlz && return def!(E, inst, w == 64 ? helper!(E, :jl_i64_ctlz, x) :
                                                         "vec2<u32>($(helper!(E, :jl_i64_ctlz, x)).x - $(64 - w)u, 0u)")
        return def!(E, inst, helper!(E, :jl_i64_cttz, w == 64 ? x : "vec2<u32>($x.x, $x.y | $(u32lit(UInt64(1) << (w - 32))))"))
    end
    f = getfield(BITCOUNTS, name)
    name === :ctpop && return def!(E, inst, "$f($x)")
    name === :ctlz && return def!(E, inst, w == 32 ? "$f($x)" : "($f($x) - $(32 - w)u)")
    def!(E, inst, w == 32 ? "$f($x)" : "$f($x | $(u32lit(UInt64(1) << w)))")
end

# funnel shifts: the high (fshl) or low (fshr) word of `x:y` shifted by `s` modulo the width
function llvmintrinsic!(E, inst, v::Union{Val{:fshl},Val{:fshr}}, t, a)
    name = typeof(v).parameters[1]
    w = intwidth(E, t)
    x, y, s = a
    w == 64 && return def!(E, inst, helper!(E, Symbol(:jl_i64_, name), x, y, "$s.x"))
    w == 32 && return def!(E, inst, helper!(E, Symbol(:jl_, name), x, y, s))
    w <= 16 || unsupported(E, "llvm.$name on $t")
    n = "($s % $(w)u)"
    xy = "(($x << $(w)u) | $y)"
    def!(E, inst, name === :fshl ? canonical("($xy << $n) >> $(w)u", w) : canonical("$xy >> $n", w))
end

function llvmintrinsic!(E, inst, ::Val{:bitreverse}, t, a)
    w = intwidth(E, t)
    w > 32 && unsupported(E, "llvm.bitreverse on $t")
    def!(E, inst, "(reverseBits($(a[1])) >> $(32 - w)u)")
end

# three-way comparisons: -1, 0 or 1, of the width of their result
function llvmintrinsic!(E, inst, v::Union{Val{:scmp},Val{:ucmp}}, t, a)
    w = intwidth(E, LLVM.value_type(operands(inst)[1]))
    issigned = v isa Val{:scmp}
    lt = intcompare(E, issigned ? API.LLVMIntSLT : API.LLVMIntULT, a[1], a[2], w)
    gt = intcompare(E, issigned ? API.LLVMIntSGT : API.LLVMIntUGT, a[1], a[2], w)
    tw = intwidth(E, t)
    one, minus1 = tw > 32 ? ("vec2<u32>(1u, 0u)", "vec2<u32>(0xffffffffu, $(mask(tw - 32)))") : ("1u", mask(tw))
    def!(E, inst, "select(select($(zerovalue(E, t)), $one, $gt), $minus1, $lt)")
end

# arithmetic with overflow: the struct {result, whether it overflowed}
const WithOverflow = Union{Val{Symbol("sadd.with.overflow")},Val{Symbol("uadd.with.overflow")},
                           Val{Symbol("ssub.with.overflow")},Val{Symbol("usub.with.overflow")},
                           Val{Symbol("smul.with.overflow")},Val{Symbol("umul.with.overflow")}}
function llvmintrinsic!(E, inst, v::WithOverflow, t, a)
    op = Symbol(split(string(typeof(v).parameters[1]), '.')[1])
    vt = LLVM.elements(t)[1]
    w = intwidth(E, vt)
    w == 1 && unsupported(E, "llvm.$op.with.overflow on i1")
    value, overflow = w > 32 ? overflow64(E, Val(op), a..., w) : overflow32(E, Val(op), a..., w)
    def!(E, inst, "$(wgsltype(E, t))($value, $overflow)")
end

inrange(s, w) = "($s < $(-(Int64(1) << (w - 1)))i || $s > $((Int64(1) << (w - 1)) - 1)i)"
function overflow32(E, op::Union{Val{:sadd},Val{:ssub}}, x, y, w)
    o = op isa Val{:sadd} ? "+" : "-"
    w == 32 || return (canonical("bitcast<u32>($(signed(x, w)) $o $(signed(y, w)))", w),
                       inrange("($(signed(x, w)) $o $(signed(y, w)))", w))
    r = "($x $o $y)"
    sign = op isa Val{:sadd} ? "(($x ^ $r) & ($y ^ $r))" : "(($x ^ $y) & ($x ^ $r))"
    (r, "(($sign >> 31u) == 1u)")
end
overflow32(E, ::Val{:uadd}, x, y, w) = w == 32 ? ("($x + $y)", "(($x + $y) < $x)") : (canonical("$x + $y", w), "(($x + $y) > $(mask(w)))")
overflow32(E, ::Val{:usub}, x, y, w) = (canonical("$x - $y", w), "($x < $y)")
function overflow32(E, ::Val{:umul}, x, y, w)
    p = helper!(E, :jl_mul_wide, x, y)
    (canonical("$p.x", w), "($p.y != 0u || $p.x > $(mask(w)))")
end
function overflow32(E, ::Val{:smul}, x, y, w)
    p = helper!(E, :jl_smul_wide, "bitcast<u32>($(signed(x, w)))", "bitcast<u32>($(signed(y, w)))")
    (canonical("$p.x", w), "($p.y != bitcast<u32>(bitcast<i32>($p.x) >> 31u) || $(signed("$p.x", 32)) != $(signed(canonical("$p.x", w), w)))")
end

function overflow64(E, op::Union{Val{:sadd},Val{:ssub}}, x, y, w)
    f = op isa Val{:sadd} ? :jl_i64_add : :jl_i64_sub
    r = helper!(E, f, signed64(x, w), signed64(y, w))
    w == 64 || return (canonical64(r, w), "any($(signed64(canonical64(r, w), w)) != $r)")
    sign = op isa Val{:sadd} ? "(($x.y ^ $r.y) & ($y.y ^ $r.y))" : "(($x.y ^ $y.y) & ($x.y ^ $r.y))"
    (r, "(($sign >> 31u) == 1u)")
end
function overflow64(E, ::Val{:uadd}, x, y, w)
    r = helper!(E, :jl_i64_add, x, y)
    w == 64 ? (r, helper!(E, :jl_i64_ult, r, x)) : (canonical64(r, w), "($r.y > $(mask(w - 32)))")
end
overflow64(E, ::Val{:usub}, x, y, w) = (canonical64(helper!(E, :jl_i64_sub, x, y), w), helper!(E, :jl_i64_ult, x, y))
function overflow64(E, ::Val{:umul}, x, y, w)
    r = helper!(E, :jl_i64_mul, x, y)
    hi = helper!(E, :jl_u64_mulhi, x, y)
    (canonical64(r, w), w == 64 ? "any($hi != vec2<u32>(0u, 0u))" : "(any($hi != vec2<u32>(0u, 0u)) || $r.y > $(mask(w - 32)))")
end
function overflow64(E, ::Val{:smul}, x, y, w)
    sx, sy = signed64(x, w), signed64(y, w)
    r = helper!(E, :jl_i64_mul, sx, sy)
    hi = helper!(E, :jl_i64_mulhi, sx, sy)
    sext = "vec2<u32>(bitcast<u32>(bitcast<i32>($r.y) >> 31u), bitcast<u32>(bitcast<i32>($r.y) >> 31u))"
    (canonical64(r, w), "(any($hi != $sext)" * (w == 64 ? ")" : " || any($(signed64(canonical64(r, w), w)) != $r))"))
end
