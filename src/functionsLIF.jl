# Relies on functions.jl

using StatsBase # for weighted sampling, mean, variance, ...
import Random # to set the random seed and shuffle arrays

abstract type AbstractLIF <: AbstractParameters end

struct LIF_parameters <: AbstractLIF
    tau_mem::Float64 # Membrane time constant [ms]
    rho_0::Float64 # Escape rate multiplier [1/ms] = [kHz]
    theta::Float64 # Sof threshold [mV]
    delta::Float64 # Sharpness of threshold [mV]
    u_rest::Float64 # Resting potentail [mV]
    u_reset::Float64 # Reset potentail [mV]
    s_max::Float64 # Refractory kernel length [ms]. A value of 4*tau_mem is good
    abs::Float64 # Absolute refractory time [ms] (would be good if always a mulitle of dt)

    eta_offset::Float64 # will be set automatically
    abs_steps::Int # Absolute refractory steps

    # Set default parameters and initialise eta_offset
    function LIF_parameters(; # ; turns args into kwargs
        tau_mem::Float64 = 10.0,  # ms
        rho_0::Float64   = 1.0,  # /ms (kHz)
        theta::Float64   = 20.0, # mV
        delta::Float64   = 4.0,  # mV
        u_rest::Float64  = 0.0,  # mV
        u_reset::Float64  = 0.0,  # mV
        s_max::Float64   = 20.0, # ms. A value of 4*tau_mem is good)
        abs::Float64     = 3.0   # ms
    )
        eta_offset = exp(-(s_max-abs)/tau_mem)
        return new(tau_mem, rho_0, theta, delta, u_rest, u_reset, s_max, abs, eta_offset)
    end

    function LIF_parameters(a::Float64, b::Float64, c::Float64, d::Float64, e::Float64, f::Float64, g::Float64, h::Float64, i::Float64)
        return new(a, b, c, d, e, f, g, h, i, j)
    end
end

struct LIF_parameters_discrete <: AbstractLIF
    tau_mem::Float64 # Membrane time constant [ms]
    rho_0::Float64 # Escape rate multiplier [1/ms] = [kHz]
    theta::Float64 # Sof threshold [mV]
    delta::Float64 # Sharpness of threshold [mV]
    u_rest::Float64 # Resting potentail [mV]
    u_reset::Float64 # Reset potentail [mV]
    k_max::Int # Refractory kernel length [steps]. A value of 4*tau_mem/dt is good
    k_abs::Int # Absolute refractory time [steps]

    eta_offset::Float64 # will be set automatically
    s_max::Float64
    abs::Float64
    dt::Float64

    # Set default parameters and initialise eta_offset
    function LIF_parameters_discrete(; # ; turns args into kwargs
        tau_mem::Float64 = 10.0,  # ms
        rho_0::Float64   = 1.0,  # /ms (kHz)
        theta::Float64   = 20.0, # mV
        delta::Float64   = 4.0,  # mV
        u_rest::Float64  = 0.0,  # mV
        u_reset::Float64 = 0.0,  # mV
        k_max::Int       = 20,   # steps. A value of 4*tau_mem/dt is good)
        k_abs::Int       = 3,    # steps
        g::global_parameters = DEFAULT_GLOBAL_PARAMETERS
    )
        eta_offset = exp(-(k_max-k_abs)*g.dt/tau_mem)
        s_max = k_max*g.dt
        abs = k_abs*g.dt
        return new(tau_mem, rho_0, theta, delta, u_rest, u_reset, k_max, k_abs, eta_offset, s_max, abs, g.dt)
    end

    # inherit from existing LIF_parameters
    function LIF_parameters_discrete(p::LIF_parameters, g::global_parameters)
        k_max = round(Int, p.s_max/g.dt)
        k_abs = round(Int, p.abs/g.dt)
        
        # redefine parameters to be a multiple of dt
        eta_offset = exp(-(k_max-k_abs)*g.dt/tau_mem)
        s_max = k_max*g.dt
        abs = k_abs*g.dt
        return new(p.tau_mem, p.rho_0, p.theta, p.delta, p.u_rest, p.u_reset, k_max, k_abs, eta_offset, s_max, abs, g.dt)
    end
end

# Allow broadcasting over this struct as if it were a scalar (automatically handles single instance vs array of instance)
Base.broadcastable(x::LIF_parameters) = Ref(x)
Base.broadcastable(x::LIF_parameters_discrete) = Ref(x)
const DEFAULT_LIF_PARAMETERS = LIF_parameters()
const DEFAULT_LIF_PARAMETERS_DISCRETE = LIF_parameters_discrete()
const LIF = LIF_parameters # alias
const LIF_discrete = LIF_parameters_discrete # alias

##########################################################################################
# Functions are defined for scalars, and are broadcast for arrays depending on the input #
##########################################################################################

function eta(s::Float64, h::Number, p::LIF_parameters)
    # Refractory kernel
    if p.abs <= s < p.s_max
        return -(h - p.u_reset)*(exp(-(s-p.abs)/p.tau_mem) - p.eta_offset)/(1 - p.eta_offset)
    elseif 0 <= s < p.abs
        return -Inf
    else
        return 0.0
    end
end
# broadcasting
function eta(s::AbstractArray{Float64}, h::Number, p::LIF_parameters)
    return broadcast(eta, s, h, p) # evaluate for all s with same parameters
end
function eta(s::AbstractArray{Float64}, h::AbstractArray{<:Number}, p::LIF_parameters)
    return broadcast(eta, s, h, p) # evaluate for all s with same parameters
end
function eta(s::AbstractArray{Float64}, h::AbstractArray{<:Number}, p::AbstractArray{LIF_parameters})
    if size(s) == size(p)
        return broadcast(eta, s, h, p) # one to one link between s, h and p
    else
        return stack(broadcast(eta, [s], h, p)) # evaluate for all s for all (h, p). stack converts from (a x b) Matrix{(c) Vector{}} to (c x a x b) Vector
    end
end

function eta(k::Int, h::Number, p::LIF_parameters_discrete)
    # Refractory kernel. Defined such that u(k+k_abs|k) = h(k+k_abs) + eta(k_abs, h(k+k_abs)) = u_reset
    if p.k_abs <= k < p.k_max
        return -(h - p.u_reset)*(exp(-(k-p.k_abs)*p.dt/p.tau_mem) - p.eta_offset)/(1 - p.eta_offset)
    elseif 0 <= k < p.k_abs
        return -Inf
    else
        return 0.0
    end
end
# broadcasting
function eta(k::AbstractArray{Int}, h::Number, p::LIF_parameters_discrete)
    return broadcast(eta, k, h, p) # evaluate for all k with same parameters
end
function eta(k::AbstractArray{Int}, h::AbstractArray{<:Number}, p::LIF_parameters_discrete)
    return broadcast(eta, k, h, p) # evaluate for all k with same parameters
end
function eta(k::AbstractArray{Int}, h::AbstractArray{<:Number}, p::AbstractArray{LIF_parameters_discrete})
    if size(k) == size(p)
        return broadcast(eta, k, h, p) # one to one link between k, h and p
    else
        return stack(broadcast(eta, [k], h, p)) # evaluate for all k for all (h, p). stack converts from (a x b) Matrix{(c) Vector{}} to (c x a x b) Vector
    end
end


function f(u::Number, p::AbstractLIF)
    # Escape function
    arg = (u - p.theta)/p.delta
    arg = min(arg, 5) # such that arg <= 5
    return p.rho_0*exp(arg) # in kHz
end
# broadcasting
function f(u::AbstractArray, p::AbstractLIF)
    return broadcast(f, u, p)
end
function f(u::AbstractArray, p::AbstractArray{<:AbstractLIF})
    return broadcast(f, u, p) # with parameters per neuron
end
# in-place broadcasting
function f!(output::AbstractArray, u::AbstractArray, p::AbstractLIF)
    broadcast!(f, output, u, p)
end
function f!(output::AbstractArray, u::AbstractArray, p::AbstractArray{<:AbstractLIF})
    broadcast!(f, output, u, p) # with parameters per neuron
end


function generate_S_stat!(out::AbstractArray{Float64, 1}, h0::Number, p::AbstractLIF, g::global_parameters)
    # Generate stationary survival distribution and write to `out` starting 0 delay,
    # such that `out[k] = S(k-1) = exp[-sum_{m'=1}^{k-1} f(η(m'Δt) + h0)Δt]`
    #
    # Note: for k > k_max this could be optimised using rho0 = f(h0).
    # but this is not done here as this is rarely needed.

    step_multiplier = isa(p, LIF_parameters_discrete) ? 1 : g.dt # either Int or Float64

    # Compute sum, initialise at m=0
    integral = 0.0 # integral(m)
    out[1] = 1.0 # by definition
    n_max = length(out)

    for k in 1:n_max-1
        age = k*step_multiplier
        rho = f(eta(age, h0, p) + h0, p)
        integral += rho * g.dt # adds term m'=m to integral

        out[k+1] = exp(-integral)
    end
    return out
end
function generate_S_stat(h0::Number, p::AbstractLIF, g::global_parameters; output_size::Union{Nothing, Int}=nothing)
    if isnothing(output_size) # default=k_max
        output_size = isa(p, LIF_parameters_discrete) ? p.k_max : Int(p.s_max / g.dt)
    end

    output = Array{Float64}(undef, output_size) # allocate output array of size output_size
    return generate_S_stat!(output, h0, p, g)
end


function gain(h0::Number, p::AbstractLIF, g::global_parameters)
    # Gain function based on the proper discrete normalisation equation, derived from discrete spiking statistics.
    # Specifically, gain(h0) = 1/<ISI> where
    # <ISI> = sum_{m=0}^{k_max-2} S(m)Δt + S(k_max-1)Δt / (1 - exp(-f(h0)Δt))
    # and
    # integral(m) = sum_{m'=1}^m f(η(m'Δt) + h0)Δt
    # S(m) = exp[-integral(m)]
    # where the tail term with k_max-1 comes from the finite refractory kernel (η(k_max Δt) = 0)

    # Get buffer size
    buffer_size = isa(p, LIF_parameters_discrete) ? (p.k_max-1) : (Int(p.s_max / g.dt) - 1)
    step_multiplier = isa(p, LIF_parameters_discrete) ? 1 : g.dt # either Int or Float64
    
    # Compute sum, initialise at m=0
    integral = 0.0 # integral(m)
    sum_S = 1.0    # sum_S(m) = sum_{m=0}^k exp(-integral(m))

    for age in (1:buffer_size-1)*step_multiplier # k from 1 to k_max-2
        rho = f(eta(age, h0, p) + h0, p)
        integral += rho * g.dt # adds term m'=m to integral

        sum_S += exp(-integral) # adds term m=k to sum_S
    end
    # Compute tail term (=sum from k_max-1 to ∞)
    integral += f(eta(buffer_size*step_multiplier, h0, p) + h0, p)*g.dt
    S_tail = exp(-integral) / (1 - exp(-f(h0, p) * g.dt))

    denominator = g.dt*(sum_S + S_tail)
    return 1 / denominator
end
# broadcasting
function gain(h0::Number, p::AbstractArray{<:AbstractLIF}, g::global_parameters)
    return broadcast(gain, h0, p, g)
end
function gain(h0::AbstractArray, p::AbstractLIF, g::global_parameters)
    return broadcast(gain, h0, p, g)
end
function gain(h0::AbstractArray, p::AbstractArray{<:AbstractLIF}, g::global_parameters)
    return broadcast(gain, h0, p, g)
end

function estimate_linear_response(I0::Number, dI::Number, p::AbstractLIF, g::global_parameters)
    # Run single integral equation for a pulse input to estimate linear response kernel
    # I0 is the input potential around which the linearisation is performed.
    if isa(p, LIF_parameters_discrete)
        buffer_size = p.k_max-1
        step_multiplier = 1
        refractory_steps = p.k_abs
    else
        buffer_size = Int(p.s_max / g.dt) - 1
        step_multiplier = g.dt
        refractory_steps = round(Int, p.abs / g.dt) # -1, as eta(s_max) is never evaluated
    end
    age_array = (1:buffer_size)*step_multiplier
    r0 = gain(I0, p, g)

    Q = initialise_Q(I0, r0, buffer_size, p, g) # shape (buffer_size)

    r = Array{Float64}(undef, g.n_steps+1)
    r[1] = r0

    h_free = Array{Float64}(undef, g.n_steps+1)
    h_free[1] = I0
    h_buffer = fill(I0, buffer_size - refractory_steps)

    I = (I0 - p.u_rest)*ones(g.n_steps + 1) # subtract u_rest as it gets added automatically to h_free
    I[1] += dI/g.dt 

    eta_array_all = eta(age_array, p.u_reset + 1.0, p) # unscaled, as scale is step-dependent; same shape as Q

    for step in 2:g.n_steps+1
        # Step 1: Update potential
        I_in = I[step-1] # rate responds to pulse on step 2
        h_free[step] = update_potential(h_free[step-1], I_in, p, g)

        # Step 2: Update Q distribution (see notes below)
        Q = circshift(Q, (1)) # move 1 back in time 
        Q[1] = r[step-1] # k=0 gives activity itself, no dt!
        h_buffer = circshift(h_buffer, (1)) # move 1 back in time 
        h_buffer[1] = h_free[step-1]

        exps_inst = exp(-f(h_free[step], p)*g.dt)
        
        buffer_indices = max.(1, collect(1:buffer_size) .- refractory_steps) # ones that get maxed get multiplied by infinity, so value to max to does not matter.
        eta_hist = (h_buffer[buffer_indices[2:end]] .- p.u_reset) .* eta_array_all[1:end-1] # from k_hat=step-buffer_size to k_hat=step-2
        eta_hist[eta_hist .== Inf] .= -Inf
        rhos_history = f(h_free[step-1] .+ eta_hist, p)
        exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
        Q[2:end] .*= exps_history

        # Step 3: Calculate new activity
        eta_now = (h_buffer[buffer_indices] .- p.u_reset) .* eta_array_all
        eta_now[eta_now .== Inf] .= -Inf
        rhos_now = f(h_free[step] .+ eta_now, p)
        exps_now = exp.(-rhos_now .* g.dt)
        r[step] = ((1 - exps_inst)/g.dt) - sum((exps_now .- exps_inst) .* Q)
    end

    G_est = (r[2:end] .- r0)*g.dt/dI # drop first step as it is just stationary state. response starts at step 2.
    G_est /= sum(G_est)
    
    return G_est
end