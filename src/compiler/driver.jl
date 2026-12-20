# Compiling a function: its statements, its return type, and constants made from it.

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

"""The type that `f::F` returns for arguments of the types `Xs` on the device, in world `world`."""
function device_return_type(@nospecialize(F::Type), @nospecialize(Xs::Type{<:Tuple}), world::UInt)
    job = CompilerJob(GPUCompiler.methodinstance(F, Xs, world), config(; kernel = false), world)
    something(Core.Compiler.typeinf_type(GPUCompiler.get_interpreter(job), job.source), Any)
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
