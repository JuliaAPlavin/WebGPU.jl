# Device intrinsics: calls of `_shader_*` functions, declared and never defined, that the compiler
# prints as WGSL or GLSL. Their methods exist only in `method_table`, so host code reaching one raises a
# MethodError instead of referring to a device symbol.

"""The method table of device code: intrinsics and overrides of Base methods."""
Base.Experimental.@MethodTable method_table

macro device_override(ex)
    esc(:(Base.Experimental.@overlay($method_table, $ex)))
end

const LLVM_TYPES = (UInt32 = "i32", Float32 = "float", Nothing = "void")

# `@intrinsic name(x::T, ...)::R "attributes"` defines `name` as a call of `_shader_name`
macro intrinsic(sig, attributes::String)
    Meta.isexpr(sig, :(::), 2) || error("@intrinsic expects name(args...)::R")
    call, R = sig.args
    name, args = call.args[1], call.args[2:end]
    argnames = [a.args[1] for a in args]
    argtypes = [a.args[2] for a in args]
    lt(T::Symbol) = getfield(LLVM_TYPES, T)
    params = join(("$(lt(T)) %$k" for (k, T) in enumerate(argtypes)), ", ")
    body = R === :Nothing ? "call void @_shader_$name($params)\n  ret void" :
                            "%r = call $(lt(R)) @_shader_$name($params)\n  ret $(lt(R)) %r"
    ir = """
        declare $(lt(R)) @_shader_$name($(join(lt.(argtypes), ", "))) #1
        define $(lt(R)) @entry($params) #0 {
          $body
        }
        attributes #0 = { alwaysinline }
        attributes #1 = { nounwind willreturn $attributes }
        """
    esc(quote
        function $name end
        @device_override @inline $name($(args...)) =
            Base.llvmcall(($ir, "entry"), $R, Tuple{$(argtypes...)}, $(argnames...))
    end)
end

# the heap is memory LLVM cannot see (`inaccessiblemem`), so it never aliases the stack
@intrinsic heap_load(word::UInt32)::UInt32 "memory(inaccessiblemem: read)"
@intrinsic heap_store(word::UInt32, value::UInt32)::Nothing "memory(inaccessiblemem: write)"
@intrinsic raise_error()::Nothing "memory(inaccessiblemem: write)"
@intrinsic arg_load(word::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic global_id(dim::UInt32)::UInt32 "memory(none) speculatable"
@intrinsic num_workgroups(dim::UInt32)::UInt32 "memory(none) speculatable"

# builtin functions: in WGSL, `_shader_fn_<name>` prints as `<name>(...)`, `_shader_fn_<name>_<member>`
# as `<name>(...).<member>`; in GLSL, as the counterpart of that
for name in (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh,
             :exp, :exp2, :log, :log2, :sign, :radians, :degrees, :frexp_fract, :modf_fract, :modf_whole)
    @eval @intrinsic $(Symbol(:fn_, name))(x::Float32)::Float32 "memory(none) speculatable"
end
@intrinsic fn_pow(x::Float32, y::Float32)::Float32 "memory(none) speculatable"
@intrinsic fn_atan2(y::Float32, x::Float32)::Float32 "memory(none) speculatable"
@intrinsic fn_clamp(x::Float32, lo::Float32, hi::Float32)::Float32 "memory(none) speculatable"
# the exponents are i32 in WGSL, and their bits here
@intrinsic fn_ldexp(x::Float32, e::UInt32)::Float32 "memory(none) speculatable"
@intrinsic fn_frexp_exp(x::Float32)::UInt32 "memory(none) speculatable"
