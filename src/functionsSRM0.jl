# Relies on functions.jl

using StatsBase # for weighted sampling, mean, variance, ...
import Random # to set the random seed and shuffle arrays

struct SRM0_parameters <: AbstractParameters
    tau_mem::Float64 # Membrane time constant [ms]
    tau_eta::Float64 # Refractory time constant [ms]
    rho_0::Float64 # Escape rate multiplier [1/ms] = [kHz]
    theta::Float64 # Sof threshold [mV]
    delta::Float64 # Sharpness of threshold [mV]
    u_rest::Float64 # Resting potentail [mV]
    eta_0::Float64 # Size of refractory kernel [mV]
    s_max::Float64 # Refractory kernel length [ms]. A value of 4*tau_eta is good
    abs::Float64 # Absolute refractory time [ms] (would be good if always a mulitle of dt)

    eta_offset::Float64 # will be set automatically

    # Set default parameters and initialise eta_offset
    function SRM0_parameters(; # ; turns args into kwargs
        tau_mem::Float64 = 10.0,  # ms
        tau_eta::Float64 = 5.0, # ms
        rho_0::Float64   = 1.0,  # /ms (kHz)
        theta::Float64   = 20.0, # mV
        delta::Float64   = 4.0,  # mV
        u_rest::Float64  = 0.0,  # mV
        eta_0::Float64  = 20.0, # mV
        s_max::Float64   = 20.0, # ms. A value of 4*tau_eta is good)
        abs::Float64     = 3.0   # ms
    )
        eta_offset = exp(-(s_max-abs)/tau_eta)
        return new(tau_mem, tau_eta, rho_0, theta, delta, u_rest, eta_0, s_max, abs, eta_offset)
    end
end

# Allow broadcasting over this struct as if it were a scalar (automatically handles single instance vs array of instance)
Base.broadcastable(x::SRM0_parameters) = Ref(x)
const DEFAULT_SRM0_PARAMETERS = SRM0_parameters()
const SRM0 = SRM0_parameters # alias

##########################################################################################
# Functions are defined for scalars, and are broadcast for arrays depending on the input #
##########################################################################################

function eta(s::Number, p::SRM0_parameters)
    # Refractory kernel
    if p.abs <= s < p.s_max
        return -p.eta_0*(exp(-(s-p.abs)/p.tau_eta) - p.eta_offset)/(1 - p.eta_offset)
    elseif 0 <= s < p.abs
        return -Inf # might cause problems but should generally be fine?
        # return -1000000.0 # ≈ -∞ ; should technically never actually be accessed in simulation with proper implementation...
    else
        return 0.0
    end
end
# broadcasting
function eta(s::AbstractArray, p::SRM0_parameters)
    return broadcast(eta, s, p) # evaluate for all s with same parameters
end
function eta(s::AbstractArray, p::AbstractArray{SRM0_parameters})
    if size(s) == size(p)
        return broadcast(eta, s, p) # one to one link between s and p
    else
        return stack(broadcast(eta, [s], p)) # evaluate for all s for all p. stack converts from (a x b) Matrix{(c) Vector{}} to (c x a x b) Vector
    end
end


function f(u::Number, p::SRM0_parameters)
    # Escape function
    arg = (u - p.theta)/p.delta
    arg = min(arg, 5.0) # such that arg <= 5
    return p.rho_0*exp(arg) # in kHz
end
# broadcasting
function f(u::AbstractArray, p::SRM0_parameters)
    return broadcast(f, u, p)
end
function f(u::AbstractArray, p::AbstractArray{SRM0_parameters})
    return broadcast(f, u, p) # with parameters per neuron
end
# in-place broadcasting
function f!(output::AbstractArray, u::AbstractArray, p::SRM0_parameters)
    broadcast!(f, output, u, p)
end
function f!(output::AbstractArray, u::AbstractArray, p::AbstractArray{SRM0_parameters})
    broadcast!(f, output, u, p) # with parameters per neuron
end


function generate_S_stat!(out::AbstractArray{Float64, 1}, h0::Number, p::SRM0_parameters, g::global_parameters)
    # Generate stationary survival distribution and write to `out` starting 0 delay,
    # such that `out[k] = S(k-1) = exp[-sum_{m'=1}^{k-1} f(η(m'Δt) + h0)Δt]`
    #
    # Note: for k > k_max this could be optimised using rho0 = f(h0).
    # but this is not done here as this is rarely needed.

    # Compute sum, initialise at m=0
    integral = 0.0 # integral(m)
    out[1] = 1.0 # by definition
    n_max = length(out)

    for k in 1:n_max-1
        age = k*g.dt
        rho = f(eta(age, p) + h0, p)
        integral += rho * g.dt # adds term m'=m to integral

        out[k+1] = exp(-integral)
    end
    return out
end
function generate_S_stat(h0::Number, p::SRM0_parameters, g::global_parameters; output_size::Union{Nothing, Int}=nothing)
    output_size = isnothing(output_size) ? Int(p.s_max / g.dt) : output_size # default=k_max

    output = Array{Float64}(undef, output_size) # allocate output array of size output_size
    return generate_S_stat!(output, h0, p, g)
end


function gain(h0::Number, p::SRM0_parameters, g::global_parameters)
    # Gain function based on the proper discrete normalisation equation, derived from discrete spiking statistics.
    # Specifically, gain(h0) = 1/<ISI> where
    # <ISI> = sum_{m=0}^{k_max-2} S(m)Δt + S(k_max-1)Δt / (1 - exp(-f(h0)Δt))
    # and
    # integral(m) = sum_{m'=1}^m f(η(m'Δt) + h0)Δt
    # S(m) = exp[-integral(m)]
    # where the tail term with k_max-1 comes from the finite refractory kernel (η(k_max Δt) = 0)

    # Get buffer size
    buffer_size = Int(p.s_max / g.dt) - 1 # = k_max-1

    # Compute sum, initialise at m=0
    integral = 0.0 # integral(m)
    sum_S = 1.0    # sum_S(m) = sum_{m=0}^k exp(-integral(m))

    for age in (1:buffer_size-1)*g.dt # k from 1 to k_max-2
        rho = f(eta(age, p) + h0, p)
        integral += rho * g.dt # adds term m'=m to integral

        sum_S += exp(-integral) # adds term m=k to sum_S
    end
    # Compute tail term (=sum from k_max-1 to ∞)
    integral += f(eta(buffer_size*g.dt, p) + h0, p)*g.dt
    S_tail = exp(-integral) / (1 - exp(-f(h0, p) * g.dt))

    denominator = g.dt*(sum_S + S_tail)
    return 1 / denominator
end
# broadcasting
function gain(h0::Number, p::AbstractArray{SRM0_parameters}, g::global_parameters)
    return broadcast(gain, h0, p, g)
end
function gain(h0::AbstractArray, p::SRM0_parameters, g::global_parameters)
    return broadcast(gain, h0, p, g)
end
function gain(h0::AbstractArray, p::AbstractArray{SRM0_parameters}, g::global_parameters)
    return broadcast(gain, h0, p, g)
end


# Function to initialise last spiking times
function generate_last_spikes(h0::Number, N::Int, p::SRM0_parameters, g::global_parameters; rng::Random.AbstractRNG=Random.default_rng())
    # Sample N times from the stationary survival distribution, returning values from 0 to -(k_max-1) = just spiked to no kernel anymore next step.
    buffer_size = Int(p.s_max / g.dt) - 1
    probs = ProbabilityWeights(ones(buffer_size+1)) # +1 as includes k=0
    
    # Fill with S(k)
    generate_S_stat!(view(probs, 1:buffer_size), h0, p, g) # k=0 to k=k_max-2
    
    # Make probability distribution
    @views probs[1:end-1] .*= gain(h0, p, g) * g.dt 
    @views probs[end] = 1 - sum(probs[1:end-1]) # replace entry at k_max-1 with all entries from k_max-1 to infinity

    # Sample 
    return -sample(rng, 0:buffer_size, probs, N) 
end
function generate_last_spikes(h0::AbstractArray{<:Number}, p::AbstractArray{SRM0_parameters}, g::global_parameters; rng::Random.AbstractRNG=Random.default_rng())
    # Sample once per neuron from their neuron-specific stationary survival distribution, returning values from 0 to -(k_max-1).
    size(h0) == size(p) || throw(ArgumentError("h0 and p must be of the same size! Found $(size(h0)) and $(size(p))."))
    
    buffer_size = Int(maximum(getproperty.(p, :s_max)) / g.dt) - 1 # maximum k_max-1
    probs = ProbabilityWeights(ones(buffer_size+1)) # +1 as includes k=0

    last_spikes_step = Array{Int}(undef, size(h0))

    @inbounds for I in eachindex(h0, p)
        # Fill with S(k)
        generate_S_stat!(view(probs, 1:buffer_size), h0[I], p[I], g) # k=0 to k=k_max-2
        
        # Make probability distribution
        @views probs[1:end-1] .*= gain(h0[I], p[I], g) * g.dt 
        @views probs[end] = 1 - sum(probs[1:end-1]) # replace entry at k_max-1 with all entries from k_max-1 to infinity

        # Sample
        last_spikes_step[I] = -sample(rng, 0:buffer_size, probs)
    end

    return last_spikes_step
end

function initialise_Q(h0::Number, r0::Number, buffer_size::Int, p::SRM0_parameters, g::global_parameters)
    # NOTE: ASSUMES THAT r0 = gain(h0)!!! (For computational gain with broadcasting)
    # buffer_size = k_max - 1
    # Calculates Q(m|0) = A S(m-1|0) for m=1 to m=k_max-1

    Q = generate_S_stat(h0, p, g, output_size=buffer_size)
    Q .*= r0
    return Q # dt not included!
end
function initialise_Q(h0::AbstractArray, r0::AbstractArray, buffer_size::Int, p::AbstractArray{SRM0_parameters}, g::global_parameters)
    size(h0) == size(p) || throw(ArgumentError("h0 and p must be of the same size! Found $(size(h0)) and $(size(p))."))
    size(h0) == size(r0) || throw(ArgumentError("h0 and r0 must be of the same size! Found $(size(h0)) and $(size(r0))."))
    
    Q = Array{Float64}(undef, buffer_size, size(h0)...) # allocate output array

    # Compute Q for each neuron
    @inbounds for I in eachindex(h0) 
        generate_S_stat!(view(Q, :, I), h0[I], p[I], g)
        @views Q[:, I] .*= r0[I]
    end

    return Q
end

function estimate_linear_response(I0::Number, dI::Number, p::SRM0_parameters, g::global_parameters)
    # Run single integral equation for a pulse input to estimate linear response kernel
    # I0 is the input potential around which the linearisation is performed.

    buffer_size = Int(p.s_max / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt
    r0 = gain(I0, p, g)

    Q = initialise_Q(I0, r0, buffer_size, p, g) # shape (buffer_size)

    r = Array{Float64}(undef, g.n_steps + 1)
    r[1] = r0

    h_free = Array{Float64}(undef, g.n_steps+1)
    h_free[1] = I0

    I = (I0 - p.u_rest)*ones(g.n_steps + 1) # subtract u_rest as it gets added automatically to h_free
    I[1] += dI/g.dt 

    eta_array_all = eta(age_array, p) # same shape as Q

    for step in 2:g.n_steps+1
        # Step 1: Update potential
        I_in = step > g.delay_steps ? I[step-g.delay_steps] : (I0 - p.u_rest)
        h_free[step] = update_potential(h_free[step-1], I_in, p, g)

        # Step 2: Update Q distribution
        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        Q[1] = r[step-1] # k=0 gives activity itself, no dt!
        
        exps_inst = exp(-f(h_free[step], p)*g.dt)
        
        rhos_history = f(h_free[step-1] .+ eta_array_all[1:end-1], p)
        exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
        Q[2:end] .*= exps_history

        # Step 3: Calculate new activity
        rhos_now = f(h_free[step] .+ eta_array_all, p)
        exps_now = exp.(-rhos_now .* g.dt)
        r[step] = ((1 - exps_inst)/g.dt) - sum((exps_now .- exps_inst) .* Q)
    end

    G_est = (r .- r0)*g.dt/dI
    G_est /= sum(G_est)
    
    return G_est
end