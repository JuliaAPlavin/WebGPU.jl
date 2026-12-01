# Julia -> LLVM (GPUCompiler) -> WGSL module.

const MAX_NESTING = 127            # brace-enclosed statements in a function
const MAX_FUNCTION_VAR_BYTES = 8192

"""The WGSL module whose entry point is `fn`, and statistics of it."""
function emit_module(fn::LLVM.Function)
    E = Emitter(fn)
    cfg = CFG(fn)
    printbody!(E, cfg, structure(cfg))
    body = String(take!(E.out))
    vars = sort!(collect(E.vars); by = v -> parse(Int, E.names[v][2:end]))
    decls = String[]
    varbytes = 0
    if E.stackbytes > 0
        push!(decls, "var stk: array<u32, $(E.stackbytes ÷ 4)>;")
        varbytes += E.stackbytes
    end
    for v in vars
        t = LLVM.value_type(v)
        push!(decls, "var $(E.names[v]): $(wgsltype(E, t));")
        varbytes += wgsllayout(E, t)[1]
    end
    varbytes <= MAX_FUNCTION_VAR_BYTES || throw(WGSLError(
        "the shader needs $varbytes bytes of function-scope variables, WGSL allows $MAX_FUNCTION_VAR_BYTES " *
        "($(E.stackbytes) bytes of them for stack memory, i.e. allocations that LLVM could not eliminate)", []))
    depth = E.maxdepth + 1
    depth <= MAX_NESTING || throw(WGSLError(
        "the shader's statements are nested $depth deep, WGSL allows $MAX_NESTING", []))
    src = join([E.structdecls; prelude(E.helpers);
                "@group(0) @binding(0) var<storage, read> args: array<u32>;";
                "@group(0) @binding(1) var<storage, read_write> heap: array<u32>;";
                "@compute @workgroup_size($(WebGPU.WORKGROUP_SIZE))";
                "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {";
                ["  " * d for d in decls];
                body * "}\n"], "\n")
    stats = (; bytes = sizeof(src), blocks = length(cfg.blocks), depth, varbytes, vars = length(vars),
             lets = length(E.names) - length(vars), stackbytes = E.stackbytes)
    return src, stats
end

function WebGPU.wgsl_info(@nospecialize(TT::Type{<:Tuple}); world::UInt = Base.tls_world_age())
    GPUCompiler.JuliaContext() do _
        mod, name = compile_llvm(TT, world)
        llvm = string(mod)
        src, stats = emit_module(LLVM.functions(mod)[name])
        (; wgsl = src, llvm, stats...)
    end
end

WebGPU.wgsl(@nospecialize(TT::Type{<:Tuple}); world::UInt = Base.tls_world_age()) = WebGPU.wgsl_info(TT; world).wgsl

"""The type that `f::F` returns for arguments of the types `Xs` on the device, in world `world`."""
function device_return_type(@nospecialize(F::Type), @nospecialize(Xs::Type{<:Tuple}), world::UInt)
    job = CompilerJob(GPUCompiler.methodinstance(F, Xs, world), config(; kernel = false), world)
    something(Core.Compiler.typeinf_type(GPUCompiler.get_interpreter(job), job.source), Any)
end

# Generators run in the world of their definition, which only sees the caller's methods through
# `world`. Each result has an edge to the method instance it was compiled from, as Enzyme's
# generated `deferred_id_codegen` does: redefining a method that the compilation inferred
# invalidates that code, and through the edge, the result.
function kernel_info_generator(world::UInt, source, self, TT)
    @nospecialize
    T = TT.parameters[1]
    wgsl = WebGPU.wgsl(T; world)
    stub = Core.GeneratedFunctionStub(identity, Core.svec(:kernel_info, :TT), Core.svec())
    ci = stub(world, source, :(($wgsl, $(hash(wgsl)))))
    ci.edges = Core.svec(GPUCompiler.methodinstance(typeof(WebGPU.entry), Tuple{Type{T}}, world))
    ci
end
@eval function WebGPU.kernel_info(TT)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, kernel_info_generator))
end

function result_eltype_generator(world::UInt, source, self, F, Xs)
    @nospecialize
    T = device_return_type(F.parameters[1], Xs.parameters[1], world)
    stub = Core.GeneratedFunctionStub(identity, Core.svec(:result_eltype, :F, :Xs), Core.svec())
    ci = stub(world, source, QuoteNode(T))
    ci.edges = Core.svec(GPUCompiler.methodinstance(F.parameters[1], Xs.parameters[1], world))
    ci
end
@eval function WebGPU.result_eltype(F, Xs)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, result_eltype_generator))
end
