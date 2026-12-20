# Julia -> LLVM (GPUCompiler) -> WGSL module, or GLSL functions.

# limits of WGSL
const MAX_NESTING = 127            # brace-enclosed statements in a function
const MAX_FUNCTION_VAR_BYTES = 8192

"""The statements of `fn`, in the text of `unit`, and the state of their printing."""
function emit_body(unit::Unit, fn::LLVM.Function)
    E = Emitter(unit, fn)
    cfg = CFG(fn)
    printbody!(E, cfg, structure(cfg))
    code = String(take!(E.out))
    vars = sort!(collect(E.vars); by = v -> parse(Int, E.names[v][2:end]))
    E.stackbytes > 0 && line!(E, stackdeclaration(E, E.stackbytes ÷ 4))
    foreach(v -> line!(E, declaration(E, E.names[v], typename(E, LLVM.value_type(v)))), vars)
    return String(take!(E.out)) * code, E
end

"""The WGSL module whose entry point is `fn`, and statistics of it."""
function emit_module(fn::LLVM.Function)
    body, E = emit_body(Unit{WGSL}(), fn)
    varbytes = E.stackbytes + sum(v -> wgsllayout(E, LLVM.value_type(v))[1], E.vars; init = 0)
    varbytes <= MAX_FUNCTION_VAR_BYTES || throw(ShaderError(WGSL,
        "the shader needs $varbytes bytes of function-scope variables, WGSL allows $MAX_FUNCTION_VAR_BYTES " *
        "($(E.stackbytes) bytes of them for stack memory, i.e. allocations that LLVM could not eliminate)", []))
    depth = E.maxdepth + 1
    depth <= MAX_NESTING || throw(ShaderError(WGSL,
        "the shader's statements are nested $depth deep, WGSL allows $MAX_NESTING", []))
    src = join([E.unit.structdecls; join(helpercode(E.unit), "\n");
                "@group(0) @binding(0) var<storage, read> args: array<u32>;";
                "@group(0) @binding(1) var<storage, read_write> heap: array<u32>;";
                "@compute @workgroup_size($(WebGPU.WORKGROUP_SIZE))";
                "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {";
                body * "}\n"], "\n")
    stats = (; bytes = sizeof(src), blocks = length(LLVM.blocks(fn)), depth, varbytes, vars = length(E.vars),
             lets = length(E.names) - length(E.vars), stackbytes = E.stackbytes)
    return src, stats
end

function WebGPU.wgsl_info(@nospecialize(TT::Type{<:Tuple}); world::UInt = Base.tls_world_age())
    WebGPU.check_argument_types(TT)
    GPUCompiler.JuliaContext() do _
        mod, entry = compile_llvm(GPUCompiler.methodinstance(typeof(WebGPU.entry), Tuple{Type{TT}}, world), world)
        llvm = string(mod)
        src, stats = emit_module(entry)
        (; wgsl = src, llvm, stats...)
    end
end

WebGPU.wgsl(@nospecialize(TT::Type{<:Tuple}); world::UInt = Base.tls_world_age()) = WebGPU.wgsl_info(TT; world).wgsl

"""The type that `f::F` returns for arguments of the types `Xs` on the device, in world `world`."""
function device_return_type(@nospecialize(F::Type), @nospecialize(Xs::Type{<:Tuple}), world::UInt)
    job = CompilerJob(GPUCompiler.methodinstance(F, Xs, world), config(; kernel = false), world)
    something(Core.Compiler.typeinf_type(GPUCompiler.get_interpreter(job), job.source), Any)
end

"""The GLSL type of a value of type `T` (`what` it is, for the error): 1 to 4 Float32s."""
function vectortype(@nospecialize(T::Type), what)
    n = isbitstype(T) ? length(WebGPU.leaves(T)) : 0
    n in 1:4 && all(((_, P),) -> P === Float32, WebGPU.leaves(T)) ||
        throw(ArgumentError("$what must consist of 1 to 4 Float32s, got $T"))
    ("float", "vec2", "vec3", "vec4")[n]
end

"""The method instance compiled into the GLSL function that computes `f(data::D, x::X)`."""
glsl_source(@nospecialize(F), @nospecialize(D), @nospecialize(X), world) =
    GPUCompiler.methodinstance(typeof(WebGPU.glsl_entry), Tuple{F, Type{D}, Type{X}}, world)

"""GLSL functions named `names` that compute `f(data::D, x::X)` for the functions `f` of types `Fs`."""
function glsl_functions(names, Fs, @nospecialize(D::Type), @nospecialize(X::Type), world::UInt)
    WebGPU.check_uniforms(D)
    argument = vectortype(X, "the argument of GLSL functions")
    GPUCompiler.JuliaContext() do _
        unit = Unit{GLSL}()
        emitted = map(names, Fs) do name, F
            Base.issingletontype(F) || throw(ArgumentError("`$name` captures values, which a GLSL function cannot: pass them in the data"))
            result = vectortype(device_return_type(F, Tuple{D, X}, world), "the result of the GLSL function `$name`")
            _, entry = compile_llvm(glsl_source(F, D, X, world), world)
            body, _ = emit_body(unit, entry)
            "$result $name($argument x) {\n  $result y;\n$body}"
        end
        join([unit.structdecls; helpercode(unit); collect(String, emitted)], "\n") * "\n"
    end
end

# Generators run in the world of their definition, which only sees the caller's methods through
# `world`. Each result has an edge to the method instances it was compiled from, as Enzyme's
# generated `deferred_id_codegen` does: redefining a method that the compilation inferred
# invalidates that code, and through the edge, the result.
function constant_code(world, source, name::Symbol, args, value, sources...)
    stub = Core.GeneratedFunctionStub(identity, Core.svec(name, args...), Core.svec())
    ci = stub(world, source, QuoteNode(value))
    ci.edges = Core.svec(sources...)
    ci
end

function kernel_info_generator(world::UInt, source, self, TT)
    @nospecialize
    T = TT.parameters[1]
    wgsl = WebGPU.wgsl(T; world)
    constant_code(world, source, :kernel_info, (:TT,), (wgsl, hash(wgsl)),
                  GPUCompiler.methodinstance(typeof(WebGPU.entry), Tuple{Type{T}}, world))
end
@eval function WebGPU.kernel_info(TT)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, kernel_info_generator))
end

function result_eltype_generator(world::UInt, source, self, F, Xs)
    @nospecialize
    T = device_return_type(F.parameters[1], Xs.parameters[1], world)
    constant_code(world, source, :result_eltype, (:F, :Xs), T,
                  GPUCompiler.methodinstance(F.parameters[1], Xs.parameters[1], world))
end
@eval function WebGPU.result_eltype(F, Xs)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, result_eltype_generator))
end

function glsl_generator(world::UInt, source, self, fs, D, X)
    @nospecialize
    names, Fs = fieldnames(fs), fieldtypes(fs)
    D, X = D.parameters[1], X.parameters[1]
    constant_code(world, source, :glsl, (:fs, :D, :X), glsl_functions(names, Fs, D, X, world),
                  (glsl_source(F, D, X, world) for F in Fs)...)
end
@eval function WebGPU.glsl(fs::NamedTuple, D::Type, X::Type)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, glsl_generator))
end
