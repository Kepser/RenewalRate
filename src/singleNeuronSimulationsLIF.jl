# Relies on FunctionsLIF.jl

struct sn_params_LIF
    I_ext::Array{Float64} # n_steps+1
    parameters::AbstractLIF
    g::global_parameters    
    N::Int

    # Array assertions
    function sn_params_LIF(I_ext::Array{Float64}, parameters::AbstractLIF, g::global_parameters; N::Int=1)
        (size(I_ext) == (g.n_steps+1,)) || throw(ArgumentError("I_ext must have size (n_steps+1,)!"))

        return new(I_ext, parameters, g, N)
    end
end

###################
# Spiking network #
###################

function run_single_spiking(simulation_params::sn_params_LIF; seed=nothing, show_progress::Bool=false)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g
    N = simulation_params.N
    
    is_discrete = typeof(parameters) == LIF_parameters_discrete
    step_multiplier = is_discrete ? 1 : g.dt # either Int or Float64

    h = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h[1] = parameters.u_rest

    did_spike = zeros(Bool, g.n_steps+1, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(h[1], N, parameters, g) .+ 1 # all same parameters
    did_spike[1, :] = (last_spikes_step .== 1)
    p_spikes = Array{Float64}(undef, N)
    
    u = Array{Float64}(undef, g.n_steps+1, N)
    u[1, :] = h[1] .+ eta((1 .- last_spikes_step)*step_multiplier, h[1], parameters)
    
    h_hat = fill(h[1], (N,)) # shape (N,)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, N*g.n_steps*1e-9), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        I = (step > g.delay_steps) ? I_ext[step-g.delay_steps] : 0.0
        h[step] = update_potential(h[step-1], I, parameters, g)

        p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step)*step_multiplier, h_hat, parameters) .+ h[step], parameters)*g.dt)

        if is_discrete
            recovered = (step .- last_spikes_step) .== parameters.k_abs # recovery when step = last_spikes_step + abs_step
        else
            recovered = abs.((step .- last_spikes_step) .- parameters.abs/g.dt) .< 0.5 # recovery when step = last_spikes_step + abs_step
        end
        h_hat[recovered] .= h[step]
        p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step)*step_multiplier, h_hat, parameters) .+ h[step], parameters)*g.dt)

        did_spike[step, :] = rand(N) .< p_spikes
        last_spikes_step[did_spike[step, :]] .= step

        u[step, :] = h[step] .+ eta((step .- last_spikes_step)*step_multiplier, h_hat, parameters)
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    return h, did_spike, u
end

function run_single_spiking_alt(simulation_params::sn_params_LIF; seed=nothing, show_progress::Bool=false)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g
    N = simulation_params.N

    did_spike = zeros(Bool, g.n_steps+1, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(parameters.u_rest, N, parameters, g) .+ 1 # all same parameters
    did_spike[1, :] = (last_spikes_step .== 1)
    p_spikes = Array{Float64}(undef, N)

    
    u = Array{Float64}(undef, g.n_steps+1, N)
    u[1, :] = parameters.u_rest .+ eta((1 .- last_spikes_step)*g.dt, parameters.u_rest, parameters)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, N*g.n_steps*1e-9), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        can_update = (step .- last_spikes_step)*g.dt .> parameters.abs
        I = (step > g.delay_steps) ? I_ext[step-g.delay_steps] : 0.0
        u[step, can_update] = broadcast(update_potential, u[step-1, can_update], I, parameters, g)
        u[step, .!can_update] .= parameters.u_reset
        p_spikes[can_update] .= 1.0 .- exp.(-f(u[step, can_update], parameters)*g.dt)

        did_spike[step, can_update] .= rand(N)[can_update] .< p_spikes[can_update]
        last_spikes_step[did_spike[step, :]] .= step
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    return u, did_spike
end



function run_single_history_dependent_rate(simulation_params::sn_params_LIF; show_progress::Bool=false)
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g 
    # implicitly N = 1

    if isa(parameters, LIF_parameters_discrete)
        buffer_size = parameters.k_max-1
        step_multiplier = 1
        refractory_steps = parameters.k_abs
    else
        buffer_size = Int(parameters.s_max / g.dt) - 1
        step_multiplier = g.dt
        refractory_steps = round(Int, parameters.abs / g.dt)
    end

    age_array = (1:buffer_size)*step_multiplier
    h_0 = parameters.u_rest
    r_0 = gain(h_0, parameters, g)

    Q = initialise_Q(h_0, r_0, buffer_size, parameters, g) # shape (buffer_size,)

    h_free = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h_free[1] = h_0
    h_buffer = fill(h_0, buffer_size - refractory_steps)

    r = Array{Float64}(undef, g.n_steps+1)
    r[1] = r_0
    eta_array_all = eta(age_array, parameters.u_reset + 1.0, parameters) # unscaled, as scale is step-dependent; same shape as Q

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, g.n_steps*1e-4), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        # Step 1: Update potential
        I = (step > g.delay_steps) ? I_ext[step-g.delay_steps] : 0.0
        h_free[step] = update_potential(h_free[step-1], I, parameters, g)

        # Step 2: Update Q distribution (see notes below)
        Q = circshift(Q, (1)) # move 1 back in time 
        Q[1] = r[step-1] # k=0 gives activity itself, no dt!
        h_buffer = circshift(h_buffer, (1)) # move 1 back in time 
        h_buffer[1] = h_free[step-1]

        # h_buffer = [k-1, k-2, ..., k-Δ, k-Δ-1, ..., k-Δ-(kmax-1)]
        # eta_all =  [  1,   2, ...,   Δ,   Δ+1, ...,      kmax-1]

        # eta_hist = [k-1|k-2, k-1|k-3, ..., k-1|k-(kmax-1)]
        #          = h[k-2+Δ, k-3+Δ, ..., k-(kmax-1)+Δ] * eta[1, 2, ..., kmax-2]
        #     = buffer[2-Δ, 3-Δ, ..., kmax-1-Δ]

        # eta_now  = [k|k-1, k|k-2, k|k-3, ..., k|k-(kmax-1)]
        #          = h[k-1+Δ, k-2+Δ, k-3+Δ, ..., k-(kmax-1)+Δ] * eta[1, 2, ..., kmax-2, kmax-1]
        #     = buffer[1-Δ, 2-Δ, 3-Δ, ..., kmax-1-Δ]

        buffer_indices = max.(1, collect(1:buffer_size) .- refractory_steps) # ones that get maxed get multiplied by infinity, so value to max to does not matter.
        eta_hist = (h_buffer[buffer_indices[2:end]] .- parameters.u_reset) .* eta_array_all[1:end-1] # from k_hat=step-buffer_size to k_hat=step-2
        eta_hist[eta_hist .== Inf] .= -Inf
        rhos_history = f(h_free[step-1] .+ eta_hist, parameters)
        exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
        Q[2:end] .*= exps_history

        # Step 3: Calculate new activity
        eta_now = (h_buffer[buffer_indices] .- parameters.u_reset) .* eta_array_all
        eta_now[eta_now .== Inf] .= -Inf
        rhos_now = f(h_free[step] .+ eta_now, parameters)
        exps_now = exp.(-rhos_now .* g.dt)
        exps_inst = exp(-f(h_free[step], parameters)*g.dt)
        r[step] = ((1 - exps_inst)/g.dt) - sum((exps_now .- exps_inst) .* Q)
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    return h_free, r
end