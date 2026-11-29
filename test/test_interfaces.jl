import EcologicalInterfaces as EI

@testset "IBMSolution SciML interface, p/callback, and EcologicalInterfaces" begin
    s = LinearSurvival(1.0, 0.0)
    g = NormalGrowth(0.5, 0.8, 0.4)
    f = FecundityRate(-1.0, 0.0, 1.0, 0.3, 1.0)
    dom = SPC.ContinuousDomain(0.0, 6.0, 30)
    n0 = zeros(30)
    n0[8:12] .= 20.0
    rates = VitalRates(s, g, f)

    @testset "IBMSolution <: SciMLBase.AbstractSciMLSolution" begin
        @test IBMSolution <: SciMLBase.AbstractSciMLSolution
        @test IBMSolution <: SciMLBase.AbstractTimeseriesSolution

        prob = IBMProblem(rates, n0, (0, 5); domain=dom, seed=1)
        @test prob.p === nothing
        @test prob.callback === nothing

        sol = solve(prob)
        @test sol isa SciMLBase.AbstractSciMLSolution
        @test sol isa SciMLBase.AbstractTimeseriesSolution
        @test SciMLBase.successful_retcode(sol)
        @test sol.alg === IBMStepping()
        @test length(sol) == 6 && size(sol) == (6,)
        @test sol[1] == n0 && sol[end] == sol.u[end]
        @test collect(sol) == sol.u
        @test sol[:] == sol.u
        sliced = sol[1:3]
        @test sliced isa IBMSolution && sliced.u == sol.u[1:3] && sliced.t == sol.t[1:3]
        @test occursin("IBMSolution", sprint(show, MIME("text/plain"), sol))
    end

    @testset "IBMProblem p and callback fields" begin
        hits = Float64[]
        cb_record = SciMLBase.DiscreteCallback((u, t, integ) -> true,
                                               integ -> push!(hits, integ.t);
                                               save_positions=(false, false))
        cb_cull = SciMLBase.DiscreteCallback((u, t, integ) -> t == 2.0,
                                             integ -> set_u!(integ, zeros(length(integ.u)));
                                             save_positions=(false, false))

        # Positional and keyword p constructors
        p_pos = IBMProblem(rates, n0, (0, 5), (harvest=0.1,); domain=dom, seed=1,
                           callback=cb_record)
        p_kw = IBMProblem(rates, n0, (0, 5); domain=dom, seed=1, p=(harvest=0.1,),
                          callback=cb_record)
        @test p_pos.p == (harvest=0.1,) && p_kw.p == (harvest=0.1,)
        @test p_pos.callback === cb_record

        empty!(hits)
        sol1 = solve(p_pos)
        @test hits == [1.0, 2.0, 3.0, 4.0, 5.0]
        @test SciMLBase.successful_retcode(sol1)

        # Call-site callback combines with prob.callback
        empty!(hits)
        sol2 = solve(p_pos; callback=cb_cull)
        @test hits == [1.0, 2.0, 3.0, 4.0, 5.0]
        @test sum(sol2.u[end]) == 0.0

        # remake supports p and callback
        p_rem = remake(p_pos; p=(harvest=0.5,), callback=cb_cull)
        @test p_rem.p == (harvest=0.5,) && p_rem.callback === cb_cull
        @test p_pos.p == (harvest=0.1,)
        @test sum(solve(p_rem).u[end]) == 0.0
    end

    @testset "EcologicalInterfaces verbs and CRN" begin
        prob = IBMProblem(rates, n0, (0, 5); domain=dom, seed=1, p=(cull_frac=0.0, scale=1.0))

        # with_parameters
        @test EI.with_parameters(prob, nothing) === prob
        @test EI.with_parameters(prob, (;)) === prob
        p_upd = EI.with_parameters(prob, (cull_frac=0.3, tspan=(0, 4)))
        @test p_upd.p == (cull_frac=0.3, scale=1.0)
        @test p_upd.tspan == (0, 4)
        @test prob.p == (cull_frac=0.0, scale=1.0) && prob.tspan == (0, 5)

        s_low = LinearSurvival(-2.0, 0.0)
        p_rates = EI.with_parameters(prob, (survival=s_low,))
        @test p_rates.rates.survival === s_low && prob.rates.survival === s

        # apply_action
        @test EI.apply_action(prob, nothing) === prob
        @test EI.apply_action(prob, EI.no_intervention) === prob
        @test EI.apply_action(prob, EI.NoIntervention()) === prob

        p_fn = EI.apply_action(prob, pr -> remake(pr; u0=pr.u0 .* 2))
        @test sum(p_fn.u0) ≈ 2 * sum(prob.u0) && sum(prob.u0) ≈ sum(n0)

        hits = Symbol[]
        cb1 = SciMLBase.DiscreteCallback((u, t, integ) -> t == 1.0,
                                         integ -> push!(hits, :first);
                                         save_positions=(false, false))
        cb2 = SciMLBase.DiscreteCallback((u, t, integ) -> t == 1.0,
                                         integ -> push!(hits, :second);
                                         save_positions=(false, false))
        p_cb1 = remake(prob; callback=cb1)
        p_cb2 = EI.apply_action(p_cb1, (callback=cb2, p=(cull_frac=0.2,)))
        @test p_cb2.callback isa SciMLBase.CallbackSet
        @test p_cb2.p == (cull_frac=0.2, scale=1.0)
        empty!(hits)
        EI.simulate(p_cb2; rng=Random.Xoshiro(5))
        @test hits == [:first, :second]

        @test_throws ArgumentError EI.apply_action(prob, (not_a_key=1,))

        # simulate CRN reproducibility
        sol_a = EI.simulate(prob; rng=Random.Xoshiro(42))
        sol_b = EI.simulate(prob; rng=Random.Xoshiro(42))
        sol_c = EI.simulate(prob; rng=Random.Xoshiro(99))
        @test sol_a.prob.seed == sol_b.prob.seed
        @test sol_a.u == sol_b.u
        @test sol_a.prob.seed != sol_c.prob.seed

        # outcome for size-structured IBM
        o = EI.outcome(sol_a)
        @test o == EI.outcome(sol_a.prob, sol_a)
        @test keys(o) == (:final, :initial, :extinct)
        @test o.initial == sum(n0)
        @test o.final == sum(sol_a.u[end])
        @test o.extinct == (o.final == 0.0 ? 1.0 : 0.0)
        @test all(v -> v isa Float64 && isfinite(v), values(o))

        # Extinction outcome check
        ext_prob = EI.apply_action(prob, (u0=zeros(30),))
        o_ext = EI.outcome(ext_prob, EI.simulate(ext_prob; rng=Random.Xoshiro(1)))
        @test o_ext.final == 0.0 && o_ext.extinct == 1.0

        # Stage-structured IBM outcomes include per-stage counts
        Qtrans = [0.0 0.0 0.0; 0.5 0.0 0.0; 0.0 0.4 0.0]
        death = [0.1, 0.1, 0.2]
        birth = zeros(3, 3)
        birth[1, 3] = 0.6
        sp = IBMProblem(StageVitalRates(Qtrans, death, birth), [40.0, 20.0, 10.0],
                        (0.0, 1.0); dt=0.05, seed=3)
        sp_low_mort = EI.with_parameters(sp, (death=[0.05, 0.05, 0.1],))
        @test sp_low_mort.rates.death == [0.05, 0.05, 0.1]
        ssol1 = EI.simulate(sp; rng=Random.Xoshiro(17))
        ssol2 = EI.simulate(sp; rng=Random.Xoshiro(17))
        @test ssol1.u == ssol2.u
        so = EI.outcome(sp, ssol1)
        @test keys(so) == (:final, :initial, :extinct, :stage_1, :stage_2, :stage_3)
        @test so.initial == 70.0
        @test so.final ≈ so.stage_1 + so.stage_2 + so.stage_3
        @test all(v -> v isa Float64 && isfinite(v), values(so))
    end
end
