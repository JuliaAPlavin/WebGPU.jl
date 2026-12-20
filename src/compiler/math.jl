# Base's Float32 math on the device: the builtin of WGSL and GLSL where they have one, with its
# accuracy and its results outside its domain (no DomainErrors). Where they have none and Base
# computes in Float64 or reads lookup tables, the plain formula in builtins. Shader compilers may
# assume that there are no infinities and NaNs, so the tests for them are on the bits.

for f in (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh,
          :exp, :exp2, :log, :log2, :sign)
    @eval @device_override @inline Base.$f(x::Float32) = $(Symbol(:fn_, f))(x)
end
@device_override @inline Base.sqrt(x::Float32) = Base.Math.sqrt_llvm(x)
@device_override @inline Base.atan(y::Float32, x::Float32) = fn_atan2(y, x)
@device_override @inline Base.:^(x::Float32, y::Float32) = fn_pow(x, y)
@device_override @inline Base.sincos(x::Float32) = (fn_sin(x), fn_cos(x))
@device_override @inline Base.clamp(x::Float32, lo::Float32, hi::Float32) = fn_clamp(x, lo, hi)
@device_override @inline Base.deg2rad(x::Float32) = fn_radians(x)
@device_override @inline Base.rad2deg(x::Float32) = fn_degrees(x)
@device_override @inline Base.ldexp(x::Float32, e::Integer) = fn_ldexp(x, Int32(e) % UInt32)
@device_override @inline Base.frexp(x::Float32) = (fn_frexp_fract(x), Int(reinterpret(Int32, fn_frexp_exp(x))))
@device_override @inline Base.modf(x::Float32) = (fn_modf_fract(x), fn_modf_whole(x))
# WGSL's `%`, the remainder of the quotient truncated: LLVM's `frem`
@device_override @inline Base.rem(x::Float32, y::Float32) =
    Base.llvmcall("%r = frem float %0, %1\nret float %r", Float32, Tuple{Float32,Float32}, x, y)
@device_override @inline Base.FastMath.exp_fast(x::Float32) = fn_exp(x)
@device_override @inline Base.FastMath.exp2_fast(x::Float32) = fn_exp2(x)
# Base's is `llvm.powi`, which WGSL has no builtin for
@device_override @inline Base.FastMath.pow_fast(x::Float32, n::Integer) = x^n

@device_override @inline Base.log10(x::Float32) = fn_log2(x) * 0.30102999566398120f0
@device_override @inline Base.expm1(x::Float32) = fn_exp(x) - 1.0f0
@device_override @inline Base.log1p(x::Float32) = fn_log(1.0f0 + x)
# WGSL's `pow` is for positive bases only
@device_override @inline Base.cbrt(x::Float32) = copysign(fn_pow(abs(x), 1.0f0 / 3.0f0), x)
@device_override @inline Base.sinpi(x::Float32) = fn_sin(Float32(π) * x)
@device_override @inline Base.cospi(x::Float32) = fn_cos(Float32(π) * x)
@device_override @inline Base.tanpi(x::Float32) = fn_tan(Float32(π) * x)

# Base's adds 0.25 - eps(0.5) and 0.25 + eps(0.5) in turn, which WGSL compilers reassociate
@device_override @inline function Base.round(x::Float32, ::RoundingMode{:NearestTiesUp})
    y = floor(x)
    copysign(ifelse(x - y >= 0.5f0, y + 1.0f0, y), x)
end

@device_override @inline Base.isfinite(x::Float32) = reinterpret(UInt32, x) & 0x7f800000 != 0x7f800000
@device_override @inline Base.isinf(x::Float32) = reinterpret(UInt32, x) & 0x7fffffff == 0x7f800000
