# State of printing one LLVM function as the body of the WGSL entry point, WGSL types, constants.
#
# Values: i1 is `bool`; other integers of up to 32 bits are `u32`, of up to 64 bits
# `vec2<u32>(low, high)` (operations in the prelude), zero-extended from their width; pointers,
# which only point into the stack (`stk`, the allocas), are `u32` byte offsets; aggregates are
# WGSL structs and arrays. Every generated identifier has a prefix that no WGSL keyword or
# reserved word has: values `v`, temporaries `t`, struct types `S`, members `m`, helpers `jl_`.

struct WGSLError <: Exception
    msg::String
    backtrace::Vector{Base.StackTraces.StackFrame}
end

function Base.showerror(io::IO, e::WGSLError)
    print(io, "WGSL compilation failed: ", e.msg)
    if !isempty(e.backtrace)
        print(io, "\nStacktrace:")
        for (k, frame) in enumerate(e.backtrace)
            print(io, "\n [$k] ", frame)
        end
    end
end

mutable struct Emitter
    dl::LLVM.DataLayout
    inst::Union{Nothing,LLVM.Instruction}     # being printed, for error backtraces
    names::Dict{LLVM.Value,String}
    vars::Set{LLVM.Value}                     # values in function-scope `var`s, the others are `let`s
    structs::Dict{LLVM.StructType,String}
    structdecls::Vector{String}
    allocas::Dict{LLVM.Value,Int}             # byte offset in the stack
    stackbytes::Int
    helpers::Set{Symbol}                      # prelude functions used
    out::IOBuffer
    depth::Int                                # brace nesting
    maxdepth::Int
end

function Emitter(fn::LLVM.Function)
    E = Emitter(LLVM.datalayout(LLVM.parent(fn)), nothing, Dict(), Set(), Dict(), String[], Dict(), 0,
                Set(), IOBuffer(), 0, 0)
    for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        E.inst = inst
        LLVM.value_type(inst) isa LLVM.VoidType || (E.names[inst] = "v$(length(E.names) + 1)")
        inst isa LLVM.AllocaInst && allocate!(E, inst)
        inst isa LLVM.PHIInst && push!(E.vars, inst)
    end
    E.inst = nothing
    return E
end

unsupported(E::Emitter, msg::AbstractString) =
    throw(WGSLError(msg, E.inst === nothing ? Base.StackTraces.StackFrame[] : GPUCompiler.backtrace(E.inst)))

# allocas share one word array, so that a pointer is one offset whichever alloca it points into
function allocate!(E::Emitter, inst::LLVM.AllocaInst)
    n = LLVM.operands(inst)[1]
    n isa LLVM.ConstantInt || unsupported(E, "a stack allocation of run-time size")
    T = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(inst))
    E.allocas[inst] = E.stackbytes
    E.stackbytes += cld(Int(LLVM.abi_size(E.dl, T)) * convert(Int, n), 8) * 8
end

line!(E::Emitter, s::AbstractString) = (print(E.out, "  "^(E.depth + 1), s, "\n"); nothing)

# ---- types ----

wgsltype(E::Emitter, t::LLVM.IntegerType) = intwidth(E, t) == 1 ? "bool" : intwidth(E, t) <= 32 ? "u32" : "vec2<u32>"
wgsltype(E::Emitter, ::LLVM.FloatType) = "f32"
wgsltype(E::Emitter, ::LLVM.PointerType) = "u32"
function wgsltype(E::Emitter, t::LLVM.ArrayType)
    n = LLVM.array_length(t)
    n == 0 && unsupported(E, "an empty LLVM array type, which WGSL cannot express")
    "array<$(wgsltype(E, LLVM.element_type(t))), $n>"
end
wgsltype(E::Emitter, t::LLVM.StructType) = get(E.structs, t) do
    fields = map(el -> wgsltype(E, el), LLVM.elements(t))
    isempty(fields) && unsupported(E, "an empty LLVM struct type, which WGSL cannot express")
    length(fields) > 1023 && unsupported(E, "a struct of $(length(fields)) fields: WGSL allows 1023")
    typedepth(t) > 15 && unsupported(E, "a type nested $(typedepth(t)) levels deep: WGSL allows 15")
    name = "S$(length(E.structs) + 1)"
    push!(E.structdecls, "struct $name { " * join(("m$(k - 1): $f" for (k, f) in enumerate(fields)), ", ") * " }")
    E.structs[t] = name
end
wgsltype(E::Emitter, t::LLVM.DoubleType) = unsupported(E, "Float64 is not supported: WGSL has no 64-bit floating point")
wgsltype(E::Emitter, t::LLVM.HalfType) = unsupported(E, "Float16 is not supported")
wgsltype(E::Emitter, t::LLVM.VectorType) =
    unsupported(E, "the SIMD vector type $t (e.g. from `VecElement` tuples or `SIMD.jl`) is not supported")
wgsltype(E::Emitter, t::LLVM.LLVMType) = unsupported(E, "the LLVM type $t is not supported")

typedepth(t::LLVM.StructType) = 1 + maximum(typedepth, LLVM.elements(t); init = 0)
typedepth(t::LLVM.ArrayType) = 1 + typedepth(LLVM.element_type(t))
typedepth(::LLVM.LLVMType) = 0

function intwidth(E::Emitter, t::LLVM.IntegerType)
    w = LLVM.width(t)
    w <= 64 && return w
    w == 128 && unsupported(E, "128-bit integers (Int128, UInt128) are not supported")
    unsupported(E, "the $w-bit integer type i$w is not supported")
end
intwidth(E::Emitter, ::LLVM.PointerType) = 32

isint(t::LLVM.LLVMType, w) = t isa LLVM.IntegerType && LLVM.width(t) == w

"""Size and alignment of the WGSL type of `t` (WGSL's memory layout rules)."""
function wgsllayout(E::Emitter, t::LLVM.LLVMType)
    if t isa LLVM.StructType
        size, align = 0, 1
        for el in LLVM.elements(t)
            s, a = wgsllayout(E, el)
            size = cld(size, a) * a + s
            align = max(align, a)
        end
        return (cld(size, align) * align, align)
    elseif t isa LLVM.ArrayType
        s, a = wgsllayout(E, LLVM.element_type(t))
        return (LLVM.array_length(t) * cld(s, a) * a, a)
    end
    n = wgsltype(E, t) == "vec2<u32>" ? 8 : 4
    return (n, n)
end

# ---- values ----

"""The WGSL zero value of `t`, which also stands for undef and poison."""
zerovalue(E::Emitter, t::LLVM.LLVMType) = "$(wgsltype(E, t))()"

u32lit(x::Integer) = "$(Int64(x % UInt32))u"

function f32lit(E::Emitter, x::Float32)
    # WGSL rejects constant expressions with infinite or NaN values: a call is not one
    isfinite(x) || (push!(E.helpers, :jl_nonfinite); return "jl_nonfinite($(u32lit(reinterpret(UInt32, x))))")
    s = replace(string(abs(x)), 'f' => 'e') * "f"
    signbit(x) ? "(-$s)" : s
end

"""The WGSL expression of `v`."""
function ex(E::Emitter, v::LLVM.Value)
    haskey(E.names, v) && return E.names[v]
    t = LLVM.value_type(v)
    if v isa LLVM.ConstantInt
        w = intwidth(E, t)
        u = LLVM.API.LLVMConstIntGetZExtValue(v)
        w == 1 && return u == 0 ? "false" : "true"
        w <= 32 && return u32lit(u)
        return "vec2<u32>($(u32lit(u)), $(u32lit(u >> 32)))"
    elseif v isa LLVM.ConstantFP
        t isa LLVM.FloatType || wgsltype(E, t)
        return f32lit(E, Float32(LLVM.API.LLVMConstRealGetDouble(v, Ref{LLVM.API.LLVMBool}())))
    elseif v isa Union{LLVM.UndefValue,LLVM.PoisonValue,LLVM.ConstantAggregateZero,LLVM.PointerNull}
        return zerovalue(E, t)
    elseif v isa Union{LLVM.ConstantStruct,LLVM.ConstantArray,LLVM.ConstantDataArray}
        n = t isa LLVM.StructType ? length(LLVM.elements(t)) : LLVM.array_length(t)
        parts = [ex(E, LLVM.Value(LLVM.API.LLVMGetAggregateElement(v, k - 1))) for k in 1:n]
        return "$(wgsltype(E, t))($(join(parts, ", ")))"
    elseif v isa LLVM.GlobalVariable
        unsupported(E, "the global variable @$(LLVM.name(v)): global constants (lookup tables, or constant " *
                       "tuples and arrays indexed at run time) are not supported")
    elseif v isa LLVM.Function
        unsupported(E, "the function @$(LLVM.name(v)) as a value")
    end
    unsupported(E, "the LLVM value $(strip(string(v)))")
end

"""Define the value of `inst` as `expr`."""
function def!(E::Emitter, inst::LLVM.Instruction, expr::AbstractString)
    inst in E.vars ? line!(E, "$(E.names[inst]) = $expr;") : line!(E, "let $(E.names[inst]) = $expr;")
end
