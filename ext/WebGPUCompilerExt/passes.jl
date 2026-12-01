# LLVM passes after GPUCompiler's optimization: one function, the entry, of structured control
# flow, for the emitter.

function prepare!(job::WGSLJob, mod::LLVM.Module, entry::LLVM.Function)
    # WGSL code is one function; the emitter reports what cannot be inlined (recursion)
    for f in LLVM.functions(mod)
        (LLVM.isdeclaration(f) || f == entry) && continue
        attrs = LLVM.function_attributes(f)
        delete!(attrs, LLVM.EnumAttribute("noinline"))
        push!(attrs, LLVM.EnumAttribute("alwaysinline"))
    end
    name = LLVM.name(entry)
    run_passes!(mod, (LLVM.AlwaysInlinerPass(), LLVM.GlobalDCEPass()), ())
    # exceptions raise the flag and return
    GPUCompiler.lower_unreachable_control_flow!(job, mod)
    # structured control flow for the walk of `structure`: one return, loops in simplified
    # form, and StructurizeCFG's regions
    run_passes!(mod, (), (LLVM.SROAPass(), LLVM.InstCombinePass(), LLVM.SimplifyCFGPass(; switch_to_lookup = false),
                          LLVM.ADCEPass(), LLVM.LowerSwitchPass(), LLVM.UnifyFunctionExitNodesPass(),
                          LLVM.FixIrreduciblePass(), LLVM.LoopSimplifyPass(), LLVM.StructurizeCFGPass()))
    return LLVM.functions(mod)[name]
end

function run_passes!(mod::LLVM.Module, module_passes, function_passes)
    LLVM.@dispose pb = LLVM.PassBuilder() begin
        foreach(p -> LLVM.add!(pb, p), module_passes)
        isempty(function_passes) || LLVM.add!(pb, LLVM.FunctionPassManager()) do fpm
            foreach(p -> LLVM.add!(fpm, p), function_passes)
        end
        LLVM.run!(pb, mod)
    end
end
