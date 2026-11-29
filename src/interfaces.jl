# EcologicalInterfaces adapter verbs for IBMProblem and IBMSolution.

_ibm_has_param(::Nothing, ::Symbol) = false
_ibm_has_param(p::NamedTuple, k::Symbol) = haskey(p, k)
_ibm_has_param(p::AbstractDict, k::Symbol) = haskey(p, k)
function _ibm_has_param(p, k::Symbol)
    return isstructtype(typeof(p)) && !(p isa AbstractArray) && !(p isa Tuple) &&
           k in fieldnames(typeof(p))
end

function _update_ibm_params(p, θ::NamedTuple)
    isempty(θ) && return p
    if p === nothing
        return θ
    elseif p isa NamedTuple
        return merge(p, θ)
    elseif p isa AbstractDict
        d = copy(p)
        for (k, v) in pairs(θ)
            d[k] = v
        end
        return d
    elseif isstructtype(typeof(p)) && !(p isa AbstractArray) && !(p isa Tuple)
        T = typeof(p)
        fns = fieldnames(T)
        for k in keys(θ)
            k in fns || throw(ArgumentError("parameter type $T has no field :$k"))
        end
        vals = ntuple(length(fns)) do i
            fn = fns[i]
            return haskey(θ, fn) ? getfield(θ, fn) : getfield(p, fn)
        end
        try
            return Base.typename(T).wrapper(vals...)
        catch
            return T(vals...)
        end
    else
        throw(ArgumentError("cannot update parameters of type $(typeof(p)) from NamedTuple $(keys(θ))"))
    end
end

function _update_rates(r::VitalRates, updates::NamedTuple)
    return VitalRates(get(updates, :survival, r.survival),
                      get(updates, :growth, r.growth),
                      get(updates, :fecundity, r.fecundity))
end
function _update_rates(r::CTVitalRates, updates::NamedTuple)
    return CTVitalRates(get(updates, :flow, r.flow),
                        get(updates, :mortality, r.mortality),
                        get(updates, :fecundity, r.fecundity),
                        get(updates, :recruit, r.recruit))
end
function _update_rates(r::StageVitalRates, updates::NamedTuple)
    Qtrans = get(updates, :Qtrans, r.Qtrans)
    death_raw = get(updates, :death, r.death)
    death = death_raw isa Real ? fill(Float64(death_raw), length(r.death)) : death_raw
    birth = get(updates, :birth, r.birth)
    return StageVitalRates(Qtrans, death, birth)
end

function _compose_ibm_callbacks(old_cb, new_cb)
    old_cb === nothing && return new_cb
    new_cb === nothing && return old_cb
    cbs = (_ibm_callbacks(old_cb)..., _ibm_callbacks(new_cb)...)
    return SciMLBase.CallbackSet(cbs...)
end

EcologicalInterfaces.with_parameters(prob::IBMProblem, ::Nothing) = prob
function EcologicalInterfaces.with_parameters(prob::IBMProblem, θ::NamedTuple)
    isempty(θ) && return prob
    rates = prob.rates
    u0 = prob.u0
    tspan = prob.tspan
    domain = prob.domain
    dt = prob.dt
    seed = prob.seed
    eviction = prob.eviction
    p = prob.p
    callback = prob.callback
    rfields = fieldnames(typeof(rates))
    r_keys = Symbol[]
    r_vals = Any[]
    p_keys = Symbol[]
    p_vals = Any[]
    for (k, v) in pairs(θ)
        if k === :p && !_ibm_has_param(p, :p)
            p = v isa NamedTuple ? _update_ibm_params(p, v) : v
        elseif k === :u0 && !_ibm_has_param(p, :u0)
            u0 = v
        elseif k === :tspan && !_ibm_has_param(p, :tspan)
            tspan = v
        elseif k === :domain && !_ibm_has_param(p, :domain)
            domain = v
        elseif k === :dt && !_ibm_has_param(p, :dt)
            dt = v
        elseif k === :seed && !_ibm_has_param(p, :seed)
            seed = v
        elseif k === :eviction && !_ibm_has_param(p, :eviction)
            eviction = v
        elseif k === :rates && !_ibm_has_param(p, :rates)
            rates = v
        elseif k === :callback && !_ibm_has_param(p, :callback)
            callback = v
        elseif k in rfields && !_ibm_has_param(p, k)
            push!(r_keys, k)
            push!(r_vals, v)
        else
            push!(p_keys, k)
            push!(p_vals, v)
        end
    end
    if !isempty(r_keys)
        rates = _update_rates(rates, NamedTuple{Tuple(r_keys)}(Tuple(r_vals)))
    end
    if !isempty(p_keys)
        p = _update_ibm_params(p, NamedTuple{Tuple(p_keys)}(Tuple(p_vals)))
    end
    return SciMLBase.remake(prob; rates, u0, tspan, domain, dt, seed, eviction, p, callback)
end
function EcologicalInterfaces.with_parameters(prob::IBMProblem, θ::AbstractDict)
    isempty(θ) && return prob
    if prob.p isa AbstractDict
        return SciMLBase.remake(prob; p=merge(prob.p, θ))
    end
    nt = NamedTuple{Tuple(Symbol(k) for k in keys(θ))}(Tuple(values(θ)))
    return EcologicalInterfaces.with_parameters(prob, nt)
end
"""
    EcologicalInterfaces.with_parameters(prob::IBMProblem, θ) -> IBMProblem

Return a new [`IBMProblem`](@ref) with parameters, vital rates, `u0`, or `tspan` updated
from `θ` without mutating `prob`.
"""
function EcologicalInterfaces.with_parameters(prob::IBMProblem, θ)
    return SciMLBase.remake(prob; p=θ)
end

EcologicalInterfaces.apply_action(prob::IBMProblem, ::Nothing) = prob
EcologicalInterfaces.apply_action(prob::IBMProblem, ::NoIntervention) = prob
function EcologicalInterfaces.apply_action(prob::IBMProblem, action::NamedTuple)
    isempty(action) && return prob
    rates = prob.rates
    u0 = prob.u0
    tspan = prob.tspan
    domain = prob.domain
    dt = prob.dt
    seed = prob.seed
    eviction = prob.eviction
    p = prob.p
    callback = prob.callback
    rfields = fieldnames(typeof(rates))
    r_keys = Symbol[]
    r_vals = Any[]
    p_keys = Symbol[]
    p_vals = Any[]
    for (k, v) in pairs(action)
        if k === :p
            p = v isa Function ? v(p) :
                v isa NamedTuple ? _update_ibm_params(p, v) : v
        elseif k === :u0
            u0 = v isa Function ? v(copy(u0)) : v
        elseif k === :tspan
            tspan = v
        elseif k === :rates
            rates = v isa Function ? v(rates) : v
        elseif k === :domain
            domain = v
        elseif k === :dt
            dt = v
        elseif k === :seed
            seed = v
        elseif k === :eviction
            eviction = v
        elseif k === :callback
            callback = _compose_ibm_callbacks(callback, v)
        elseif k in rfields
            push!(r_keys, k)
            push!(r_vals, v)
        elseif _ibm_has_param(p, k)
            push!(p_keys, k)
            push!(p_vals, v)
        else
            throw(ArgumentError("unknown action key :$k for IBMProblem"))
        end
    end
    if !isempty(r_keys)
        rates = _update_rates(rates, NamedTuple{Tuple(r_keys)}(Tuple(r_vals)))
    end
    if !isempty(p_keys)
        p = _update_ibm_params(p, NamedTuple{Tuple(p_keys)}(Tuple(p_vals)))
    end
    return SciMLBase.remake(prob; rates, u0, tspan, domain, dt, seed, eviction, p, callback)
end
"""
    EcologicalInterfaces.apply_action(prob::IBMProblem, action) -> IBMProblem

Return a new [`IBMProblem`](@ref) under management intervention `action` without mutating
`prob`. Supports `nothing`, `NoIntervention()`, any callable `action(prob)`, or a
`NamedTuple` updating `:p`, `:u0`, `:tspan`, `:rates`, `:callback` (composed via
`CallbackSet` if `prob.callback` is already set), vital-rate fields, or parameter keys in
`prob.p`.
"""
function EcologicalInterfaces.apply_action(prob::IBMProblem, action)
    return action(prob)
end

"""
    EcologicalInterfaces.simulate(prob::IBMProblem; rng=nothing, kwargs...) -> IBMSolution

Run `prob` once. When `rng` is supplied, reseeds the problem via
`remake(prob; seed = rand(rng, UInt64))` so common random numbers (CRN) remain aligned
across actions.
"""
function EcologicalInterfaces.simulate(prob::IBMProblem; rng=nothing, kwargs...)
    p = rng === nothing ? prob : SciMLBase.remake(prob; seed=rand(rng, UInt64))
    return solve(p, IBMStepping(); kwargs...)
end

"""
    EcologicalInterfaces.outcome(sol::IBMSolution) -> NamedTuple
    EcologicalInterfaces.outcome(prob::IBMProblem, sol::IBMSolution) -> NamedTuple

Extract finite real ecological outcomes from an [`IBMSolution`](@ref):
`(; final, initial, extinct)`, plus per-stage final counts `:stage_1`, `:stage_2`, … when
`prob` is stage-structured (`StageVitalRates`).
"""
function EcologicalInterfaces.outcome(prob::IBMProblem, sol::IBMSolution)
    u_start = isempty(sol.u) ? prob.u0 : sol.u[1]
    u_end = isempty(sol.u) ? prob.u0 : sol.u[end]
    total_start = sum(u_start)
    total_end = sum(u_end)
    base = (final=float(total_end),
            initial=float(total_start),
            extinct=total_end == 0 ? 1.0 : 0.0)
    if prob.rates isa StageVitalRates
        n = length(u_end)
        ks = ntuple(i -> Symbol(:stage_, i), n)
        vs = ntuple(i -> float(u_end[i]), n)
        return merge(base, NamedTuple{ks}(vs))
    end
    return base
end
EcologicalInterfaces.outcome(sol::IBMSolution) = EcologicalInterfaces.outcome(sol.prob, sol)
