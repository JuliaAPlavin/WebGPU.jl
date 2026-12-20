# What differs between the output languages: all the syntax that WGSL and GLSL do not share. The
# GLSL is the common subset of `#version 410 core` and `#version 300 es`.

# ---- types and values: integers are unsigned, signed operations convert from and to `i32` ----

typenames(::Emitter{WGSL}) = (bool = "bool", i32 = "i32", u32 = "u32", u64 = "vec2<u32>", f32 = "f32")
typenames(::Emitter{GLSL}) = (bool = "bool", i32 = "int", u32 = "uint", u64 = "uvec2", f32 = "float")

arraytype(E::Emitter{WGSL}, t::LLVM.LLVMType, n) = "array<$(typename(E, t)), $n>"
function arraytype(E::Emitter{GLSL}, t::LLVM.LLVMType, n)
    t isa LLVM.ArrayType && unsupported(E, "an array of arrays is not supported in GLSL")
    "$(typename(E, t))[$n]"
end

function structdecl(E::Emitter{WGSL}, name, t::LLVM.StructType, fields)
    length(fields) > 1023 && unsupported(E, "a struct of $(length(fields)) fields: WGSL allows 1023")
    typedepth(t) > 15 && unsupported(E, "a type nested $(typedepth(t)) levels deep: WGSL allows 15")
    "struct $name { " * join(("m$(k - 1): $f" for (k, f) in enumerate(fields)), ", ") * " }"
end
structdecl(::Emitter{GLSL}, name, ::LLVM.StructType, fields) =
    "struct $name { " * join("$f m$(k - 1); " for (k, f) in enumerate(fields)) * "};"

"""The zero value of `t`, which also stands for undef and poison."""
zerovalue(E::Emitter{WGSL}, t::LLVM.LLVMType) = "$(typename(E, t))()"
zerovalue(E::Emitter{GLSL}, t::Union{LLVM.StructType,LLVM.ArrayType}) =
    "$(typename(E, t))($(join((zerovalue(E, et) for et in elementtypes(t)), ", ")))"
function zerovalue(E::Emitter{GLSL}, t::LLVM.LLVMType)
    name, T = typename(E, t), typenames(E)
    name == T.bool ? "false" : name == T.f32 ? "0.0f" : name == T.u64 ? "uvec2(0u, 0u)" : "0u"
end

i32lit(::Emitter{WGSL}, x::Integer) = "$(x)i"
i32lit(::Emitter{GLSL}, x::Integer) = "$x"

"""The same bits as another type: `u32` as `i32`, `i32` as `u32`, `f32` as `u32`, `u32` as `f32`."""
asint(::Emitter{WGSL}, e) = "bitcast<i32>($e)"
asint(::Emitter{GLSL}, e) = "int($e)"
asuint(::Emitter{WGSL}, e) = "bitcast<u32>($e)"
asuint(::Emitter{GLSL}, e) = "uint($e)"
floatbits(::Emitter{WGSL}, e) = "bitcast<u32>($e)"
floatbits(::Emitter{GLSL}, e) = "floatBitsToUint($e)"
bitsfloat(::Emitter{WGSL}, e) = "bitcast<f32>($e)"
bitsfloat(::Emitter{GLSL}, e) = "uintBitsToFloat($e)"

# ---- operations ----

"""`yes` where `c`, `no` elsewhere, for scalars and 64-bit integers."""
select(::Emitter{WGSL}, no, yes, c) = "select($no, $yes, $c)"
select(::Emitter{GLSL}, no, yes, c) = "($c ? $yes : $no)"

and(::Emitter{WGSL}) = "&"
and(::Emitter{GLSL}) = "&&"
or(::Emitter{WGSL}) = "|"
or(::Emitter{GLSL}) = "||"

# floats that differ and are not NaN; WGSL compilers may assume that there are no NaNs
ordereddiffer(::Emitter{WGSL}, a, b) = "($a != $b)"
ordereddiffer(::Emitter{GLSL}, a, b) = "($a < $b || $a > $b)"

# 64-bit integers
equal64(::Emitter{WGSL}, a, b) = "all($a == $b)"
equal64(::Emitter{GLSL}, a, b) = "($a == $b)"
differ64(::Emitter{WGSL}, a, b) = "any($a != $b)"
differ64(::Emitter{GLSL}, a, b) = "($a != $b)"

# the remainders of the truncated quotient; GLSL's `%` is undefined for negative integers, and
# does not take floats
signedrem(::Emitter{WGSL}, a, b) = "$a % $b"
signedrem(::Emitter{GLSL}, a, b) = "$a - $b * ($a / $b)"
floatrem(::Emitter{WGSL}, a, b) = "($a % $b)"
floatrem(::Emitter{GLSL}, a, b) = "($a - $b * trunc($a / $b))"

"""A call of the builtin function `f`, by its WGSL name; `f_member` is a member of its result."""
function builtin(::Emitter{WGSL}, f::Symbol, args...)
    name, members... = split(string(f), '_')
    "$name($(join(args, ", ")))" * join(".$m" for m in members)
end
builtin(E::Emitter{GLSL}, f::Symbol, args...) = builtin(E, Val(f), args...)
builtin(::Emitter{GLSL}, ::Val{f}, args...) where {f} = "$f($(join(args, ", ")))"
builtin(::Emitter{GLSL}, ::Val{:fma}, a, b, c) = "($a * $b + $c)"
builtin(::Emitter{GLSL}, ::Val{:round}, a) = "roundEven($a)"
builtin(::Emitter{GLSL}, ::Val{:atan2}, y, x) = "atan($y, $x)"
builtin(::Emitter{GLSL}, ::Val{:modf_whole}, a) = "trunc($a)"
builtin(::Emitter{GLSL}, ::Val{:modf_fract}, a) = "($a - trunc($a))"
builtin(E::Emitter{GLSL}, ::Union{Val{:ldexp},Val{:frexp_fract},Val{:frexp_exp}}, args...) =
    unsupported(E, "ldexp and frexp are not supported in GLSL")
builtin(E::Emitter{GLSL}, ::Union{Val{:countOneBits},Val{:countLeadingZeros},Val{:countTrailingZeros},Val{:reverseBits}}, a) =
    unsupported(E, "counting and reversing the bits of integers are not supported in GLSL")

# ---- statements ----

definition(::Emitter{WGSL}, name, t::LLVM.LLVMType, expr) = "let $name = $expr;"
definition(E::Emitter{GLSL}, name, t::LLVM.LLVMType, expr) = "$(typename(E, t)) $name = $expr;"
declaration(::Emitter{WGSL}, name, type) = "var $name: $type;"
declaration(::Emitter{GLSL}, name, type) = "$type $name;"
stackdeclaration(E::Emitter{WGSL}, words) = declaration(E, "stk", "array<u32, $words>")
stackdeclaration(E::Emitter{GLSL}, words) = declaration(E, "stk", "uint[$words]")
loophead(::Emitter{WGSL}) = "loop {"
loophead(::Emitter{GLSL}) = "for (;;) {"
returnstatement(::Emitter{WGSL}) = "return;"
returnstatement(::Emitter{GLSL}) = "return y;"

# ---- device intrinsics (src/device/intrinsics.jl), other than builtin functions ----

intrinsic!(E::Emitter, inst, ::Val{name}, a) where {name} =
    unsupported(E, "the device function `$name` is not supported in $(language(E))")

intrinsic!(E::Emitter{WGSL}, inst, ::Val{:heap_load}, a) = def!(E, inst, "heap[$(a[1])]")
intrinsic!(E::Emitter{WGSL}, inst, ::Val{:heap_store}, a) = line!(E, "heap[$(a[1])] = $(a[2]);")
intrinsic!(E::Emitter{WGSL}, inst, ::Val{:raise_error}, a) = line!(E, "heap[0] = 1u;")
intrinsic!(E::Emitter{WGSL}, inst, ::Val{:arg_load}, a) = def!(E, inst, "args[$(a[1])]")
intrinsic!(E::Emitter{WGSL}, inst, ::Val{:global_id}, a) = def!(E, inst, "gid[$(a[1])]")
intrinsic!(E::Emitter{WGSL}, inst, ::Val{:num_workgroups}, a) = def!(E, inst, "nwg[$(a[1])]")

intrinsic!(E::Emitter{GLSL}, inst, ::Val{:raise_error}, a) =
    unsupported(E, "the code may throw an exception, which GLSL cannot report")

"""The integer that operand `k` of `inst`, always a constant, is."""
constant(inst, k) = convert(Int, operands(inst)[k])
"""The `k`-th of the `n` components of the variable `v`, a float or a vector."""
component(v, k, n) = n == 1 ? v : "$v.$("xyzw"[k])"
intrinsic!(E::Emitter{GLSL}, inst, ::Val{:argument}, a) = def!(E, inst, component("x", constant(inst, 1), constant(inst, 2)))
intrinsic!(E::Emitter{GLSL}, inst, ::Val{:result}, a) = line!(E, "$(component("y", constant(inst, 1), constant(inst, 2))) = $(a[3]);")

uniform(inst) = string(WebGPU.uniform_name(constant(inst, 1)))
intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:uniform_Float32},Val{:uniform_UInt32}}, a) = def!(E, inst, uniform(inst))
intrinsic!(E::Emitter{GLSL}, inst, ::Val{:uniform_Int32}, a) = def!(E, inst, asuint(E, uniform(inst)))
intrinsic!(E::Emitter{GLSL}, inst, ::Val{:uniform_Bool}, a) = def!(E, inst, select(E, "0u", "1u", uniform(inst)))
intrinsic!(E::Emitter{GLSL}, inst, ::Union{Val{:texture2},Val{:texture3}}, a) =
    def!(E, inst, "textureLod(jl_t$(constant(inst, 1)), vec$(length(a) - 1)($(join(a[2:end], ", "))), 0.0).r")
