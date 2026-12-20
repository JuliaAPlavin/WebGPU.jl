# State of printing one LLVM function as the body of a WGSL or GLSL function, types, constants.
#
# Values: i1 is `bool`; other integers of up to 32 bits are `u32`, of up to 64 bits
# `vec2<u32>(low, high)` (operations in the prelude), zero-extended from their width; pointers,
# which only point into the stack (`stk`, the allocas), are `u32` byte offsets; aggregates are
# structs and arrays (these are the WGSL names of the types, see language.jl for GLSL's). Every
# generated identifier has a prefix that no keyword or reserved word has: values `v`,
# temporaries `t`, struct types `S`, members `m`, helpers `jl_`.

abstract type Language end
struct WGSL <: Language end
struct GLSL <: Language end

struct ShaderError <: Exception
    language::Type{<:Language}
    msg::String
    backtrace::Vector{Base.StackTraces.StackFrame}
end

function Base.showerror(io::IO, e::ShaderError)
    print(io, nameof(e.language), " compilation failed: ", e.msg)
    if !isempty(e.backtrace)
        print(io, "\nStacktrace:")
        for (k, frame) in enumerate(e.backtrace)
            print(io, "\n [$k] ", frame)
        end
    end
end

"""What the functions of one shader text share."""
struct Unit{L<:Language}
    structs::Dict{LLVM.StructType,String}
    structdecls::Vector{String}
    helpers::Set{Symbol}                      # prelude functions used
end
Unit{L}() where {L} = Unit{L}(Dict(), String[], Set())

mutable struct Emitter{L<:Language}
    const unit::Unit{L}
    dl::LLVM.DataLayout
    inst::Union{Nothing,LLVM.Instruction}     # being printed, for error backtraces
    names::Dict{LLVM.Value,String}
    vars::Set{LLVM.Value}                     # values in function-scope `var`s, the others are `let`s
    allocas::Dict{LLVM.Value,Int}             # byte offset in the stack
    stackbytes::Int
    out::IOBuffer
    depth::Int                                # brace nesting
    maxdepth::Int
end

function Emitter(unit::Unit{L}, fn::LLVM.Function) where {L}
    E = Emitter{L}(unit, LLVM.datalayout(LLVM.parent(fn)), nothing, Dict(), Set(), Dict(), 0, IOBuffer(), 0, 0)
    for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        E.inst = inst
        LLVM.value_type(inst) isa LLVM.VoidType || (E.names[inst] = "v$(length(E.names) + 1)")
        inst isa LLVM.AllocaInst && allocate!(E, inst)
        inst isa LLVM.PHIInst && push!(E.vars, inst)
    end
    E.inst = nothing
    return E
end

language(::Emitter{L}) where {L} = nameof(L)

unsupported(E::Emitter{L}, msg::AbstractString) where {L} =
    throw(ShaderError(L, msg, E.inst === nothing ? Base.StackTraces.StackFrame[] : GPUCompiler.backtrace(E.inst)))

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

function typename(E::Emitter, t::LLVM.IntegerType)
    T, w = typenames(E), intwidth(E, t)
    w == 1 ? T.bool : w <= 32 ? T.u32 : T.u64
end
typename(E::Emitter, ::LLVM.FloatType) = typenames(E).f32
typename(E::Emitter, ::LLVM.PointerType) = typenames(E).u32
function typename(E::Emitter, t::LLVM.ArrayType)
    n = LLVM.array_length(t)
    n == 0 && unsupported(E, "an empty LLVM array type, which $(language(E)) cannot express")
    arraytype(E, LLVM.element_type(t), n)
end
typename(E::Emitter, t::LLVM.StructType) = get(E.unit.structs, t) do
    fields = map(el -> typename(E, el), LLVM.elements(t))
    isempty(fields) && unsupported(E, "an empty LLVM struct type, which $(language(E)) cannot express")
    name = "S$(length(E.unit.structs) + 1)"
    push!(E.unit.structdecls, structdecl(E, name, t, fields))
    E.unit.structs[t] = name
end
typename(E::Emitter, t::LLVM.DoubleType) = unsupported(E, "Float64 is not supported in $(language(E))")
typename(E::Emitter, t::LLVM.HalfType) = unsupported(E, "Float16 is not supported")
typename(E::Emitter, t::LLVM.VectorType) =
    unsupported(E, "the SIMD vector type $t (e.g. from `VecElement` tuples or `SIMD.jl`) is not supported")
typename(E::Emitter, t::LLVM.LLVMType) = unsupported(E, "the LLVM type $t is not supported")

"""The element types of an aggregate."""
elementtypes(t::LLVM.StructType) = collect(LLVM.elements(t))
elementtypes(t::LLVM.ArrayType) = fill(LLVM.element_type(t), LLVM.array_length(t))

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
function wgsllayout(E::Emitter{WGSL}, t::LLVM.LLVMType)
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
    n = typename(E, t) == typenames(E).u64 ? 8 : 4
    return (n, n)
end

# ---- values ----

u32lit(x::Integer) = "$(Int64(x % UInt32))u"

function f32lit(E::Emitter, x::Float32)
    # WGSL rejects constant expressions with infinite or NaN values: a call is not one
    isfinite(x) || return helper!(E, :jl_nonfinite, u32lit(reinterpret(UInt32, x)))
    s = replace(string(abs(x)), 'f' => 'e') * "f"
    signbit(x) ? "(-$s)" : s
end

"""The 64-bit integer of the words `lo` and `hi`."""
wide(E::Emitter, lo, hi) = "$(typenames(E).u64)($lo, $hi)"

"""The expression of `v`."""
function ex(E::Emitter, v::LLVM.Value)
    haskey(E.names, v) && return E.names[v]
    t = LLVM.value_type(v)
    if v isa LLVM.ConstantInt
        w = intwidth(E, t)
        u = LLVM.API.LLVMConstIntGetZExtValue(v)
        w == 1 && return u == 0 ? "false" : "true"
        w <= 32 && return u32lit(u)
        return wide(E, u32lit(u), u32lit(u >> 32))
    elseif v isa LLVM.ConstantFP
        t isa LLVM.FloatType || typename(E, t)
        return f32lit(E, Float32(LLVM.API.LLVMConstRealGetDouble(v, Ref{LLVM.API.LLVMBool}())))
    elseif v isa Union{LLVM.UndefValue,LLVM.PoisonValue,LLVM.ConstantAggregateZero,LLVM.PointerNull}
        return zerovalue(E, t)
    elseif v isa Union{LLVM.ConstantStruct,LLVM.ConstantArray,LLVM.ConstantDataArray}
        n = t isa LLVM.StructType ? length(LLVM.elements(t)) : LLVM.array_length(t)
        parts = [ex(E, LLVM.Value(LLVM.API.LLVMGetAggregateElement(v, k - 1))) for k in 1:n]
        return "$(typename(E, t))($(join(parts, ", ")))"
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
    name = E.names[inst]
    line!(E, inst in E.vars ? "$name = $expr;" : definition(E, name, LLVM.value_type(inst), expr))
end
