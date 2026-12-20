# LLVM passes after GPUCompiler's optimization: one function, the entry, of structured control
# flow, for the emitter.

function prepare!(job::ShaderJob, mod::LLVM.Module, entry::LLVM.Function)
    # the shader code is one function; the emitter reports what cannot be inlined (recursion)
    for f in LLVM.functions(mod)
        (LLVM.isdeclaration(f) || f == entry) && continue
        attrs = LLVM.function_attributes(f)
        delete!(attrs, LLVM.EnumAttribute("noinline"))
        push!(attrs, LLVM.EnumAttribute("alwaysinline"))
    end
    name = LLVM.name(entry)
    run_passes!(mod, (LLVM.AlwaysInlinerPass(), LLVM.GlobalDCEPass()), ())
    continue_after_throws!(LLVM.functions(mod)[name])
    # the other exceptions raise the flag and return
    GPUCompiler.lower_unreachable_control_flow!(job, mod)
    # structured control flow for the walk of `structure`: one return, loops in simplified
    # form, and StructurizeCFG's regions
    run_passes!(mod, (), (LLVM.SROAPass(), LLVM.InstCombinePass(), LLVM.SimplifyCFGPass(; switch_to_lookup = false),
                          LLVM.ADCEPass(), LLVM.LowerSwitchPass(), LLVM.UnifyFunctionExitNodesPass(),
                          LLVM.FixIrreduciblePass(), LLVM.LoopSimplifyPass(), LLVM.StructurizeCFGPass()))
    return LLVM.functions(mod)[name]
end

iscall(i, name) = i isa LLVM.CallInst && LLVM.called_operand(i) isa LLVM.Function && LLVM.name(LLVM.called_operand(i)) == name

"""
A throw behind a two-way branch raises the error flag and the code carries on as if its check
had passed: a check in a loop is then no exit of the loop, which StructurizeCFG would turn into
values carried out of the loop through every check.
"""
function continue_after_throws!(fn::LLVM.Function)
    throws = filter(t -> any(i -> iscall(i, "gpu_exception_site"), LLVM.instructions(t)), collect(LLVM.blocks(fn)))
    LLVM.@dispose b = LLVM.IRBuilder() begin
        for t in throws, p in collect(LLVM.predecessors(t))
            br = LLVM.terminator(p)
            br isa LLVM.BrInst && LLVM.isconditional(br) || continue
            succ = collect(LLVM.successors(br))
            passed = only(filter(!=(t), succ))
            raise = LLVM.BasicBlock(fn, "thrown")
            LLVM.position!(b, LLVM.at_end(raise))
            clones = Dict{LLVM.Value,LLVM.Value}()
            for i in LLVM.instructions(t)
                (LLVM.isterminator(i) || iscall(i, "llvm.trap")) && continue
                c = LLVM.Instruction(LLVM.API.LLVMInstructionClone(i))
                for (k, o) in enumerate(LLVM.operands(c))
                    haskey(clones, o) && (LLVM.operands(c)[k] = clones[o])
                end
                LLVM.API.LLVMInsertIntoBuilder(b, c)
                clones[i] = c
            end
            LLVM.br!(b, passed)
            foreach(k -> succ[k] == t && (LLVM.successors(br)[k] = raise), eachindex(succ))
            for phi in LLVM.instructions(passed)
                phi isa LLVM.PHIInst || break
                push!(LLVM.incoming(phi), (only(unique(v for (v, q) in LLVM.incoming(phi) if q == p)), raise))
            end
        end
    end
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
