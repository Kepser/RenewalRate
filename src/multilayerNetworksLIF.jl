# Relies on FunctionsLIF.jl

######################
# Network parameters #
######################

struct ff_params_LIF
    F::Array{Float64} # incoming weights, n_layers x P x N
    G::Array{Float64} # outgoing weights, n_layers x P x N
    J::Float64 # weight scaling
    lambda_in::Array{Float64} # n_steps+1 x P
    
    hidden_parameters::Array{<:AbstractLIF} # n_layers x N
    out_parameters::AbstractParameters
    g::global_parameters

    # inferred parameters
    N::Int # number of neurons per layer (N_out = P)
    P::Int # number of patterns
    n_layers::Int # number of hidden layers
    

    # Array assertions and size inference
    function ff_params_LIF(F, G, J, lambda_in, hidden_parameters, out_parameters, g)
        size(F) == size(G) || throw(ArgumentError("F and G must have the same size!"))
        n_layers, P, N = size(F)

        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must have size (n_layers, N)!"))
        (size(lambda_in) == (g.n_steps+1, P)) || throw(ArgumentError("lambda_in must have size (n_steps+1, P)!"))

        return new(F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers)
    end
end

function generate_ff_params_LIF(N::Int, P::Int, n_layers::Int, lambda_in::AbstractArray{<:Number}; homogeneous_parameters=nothing, hidden_parameters=nothing, α::Number=1, J::Number=1, g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, discrete=false, seed=nothing)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end

    T = discrete ? LIF_parameters_discrete : LIF_parameters
    out_parameters = T(u_rest=0.0)

    if isnothing(hidden_parameters)
        if !isnothing(homogeneous_parameters)
            # Executes when homogeneous_parameters is given but not hidden_parameters
            isa(homogeneous_parameters, AbstractLIF) || throw(ArgumentError("homogeneous_parameters must be of type LIF_parameters or LIF_parameters_discrete"))
            hidden_parameters = fill(homogeneous_parameters, (n_layers, N))
        else
            # Generate neuron parameters when none are given
            hidden_parameters = Array{T}(undef, n_layers, N)

            # Define distributions to sample parameters from
            abs_dist = Truncated(Normal(5, 1), 3, 10)
            u_rest_dist = Truncated(Normal(10, 3), 0, 15)
            u_reset_dist = Truncated(Normal(-2, 3), -10, 0)
            delta_dist = Truncated(Normal(4, 0.75), 0.75, 5)
            theta_dist = Truncated(Normal(22, 1), 20, 30)
            rho_0_dist = Truncated(Normal(1, 0.25), 0.5, 1.5)

            for l in 1:n_layers
                for i in 1:N
                    if discrete
                        hidden_parameters[l, i] = LIF_parameters_discrete(k_abs = round(Int, rand(abs_dist) / g.dt), u_rest = rand(u_rest_dist), u_reset = rand(u_reset_dist), delta = rand(delta_dist),
                                                            theta = rand(theta_dist), rho_0 = rand(rho_0_dist), k_max = round(Int, 40.0 / g.dt))
                    else
                        hidden_parameters[l, i] = LIF_parameters(abs = rand(abs_dist), u_rest = rand(u_rest_dist), u_reset = rand(u_reset_dist), delta = rand(delta_dist),
                                                            theta = rand(theta_dist), rho_0 = rand(rho_0_dist), s_max = 40.0)
                    end
                end
            end
        end
    else
        # hidden_parameters is given; homogeneous_parameters is ignored
        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must be of size (n_layers, N)!"))
        isa(hidden_parameters[1], AbstractLIF) || throw(ArgumentError("hidden_parameters must have entries of type LIF_parameters_discrete"))
    end

    F, G = generate_connectivity(P, hidden_parameters, α=α, g=g, seed=seed)
    lambda_in_scaled = α * copy(lambda_in)

    return ff_params_LIF(F, G, J, lambda_in_scaled, hidden_parameters, out_parameters, g)
end

###########
# Spiking #
###########

function run_spiking(network_params::ff_params_LIF; seed=nothing, show_progress::Bool=false)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    hidden_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    is_discrete = isa(hidden_parameters[1], LIF_parameters_discrete)
    step_multiplier = is_discrete ? 1 : g.dt # either Int or Float64

    h = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h[1, :, :] = getproperty.(hidden_parameters, :u_rest)
    
    h_out = Array{Float64}(undef, g.n_steps+1, P)
    h_out[1, :] .= out_parameters.u_rest

    all_lambda = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda[:, 1, :] = lambda_in ./ J # = λ_0/J

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(h[1, :, :]...), vcat(hidden_parameters...), g), size(h[1, :, :])) .+ 1 # from individual parameters
    # last_spikes_step = reshape(generate_last_spikes(h[1, 1, 1], N, hidden_parameters[1, 1], g), (1, N)) .+ 1 # all same parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

    h_hat = copy(h[1, :, :]) # h at time (t_spike + abs)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_in = zeros(N)
            
            if step > g.delay_steps
                I_in = J * F[l, :, :]' * all_lambda[step-g.delay_steps, l, :] # λ_1 is input layer
            end # else: I_in = 0 (holds by default)

            h[step, l, :] = broadcast(update_potential, h[step-1, l, :], I_in, hidden_parameters[l, :], [g])
            
            if is_discrete
                recovered = (step .- last_spikes_step[l, :]) .== getproperty.(hidden_parameters[l, :], :k_abs) # recovery when step = last_spikes_step + abs_step
            else
                recovered = abs.((step .- last_spikes_step[l, :]) .- getproperty.(hidden_parameters[l, :], :abs)/g.dt) .< 0.5 # recovery when step = last_spikes_step + abs_step
            end
            h_hat[l, recovered] .= h[step, l, recovered]
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*step_multiplier, h_hat[l, :], hidden_parameters[l, :]) .+ h[step, l, :], hidden_parameters[l, :])*g.dt)

            did_spike[step, l, :] = rand(N) .< p_spikes
            last_spikes_step[l, did_spike[step, l, :]] .= step

            all_lambda[step, l+1, :] = G[l, :, :] * did_spike[step, l, :] / g.dt / N
            
            # u[step, l, :] = h[step, l, :] .+ eta((step .- last_spikes_step[l, :])*step_multiplier, h_hat[l, :], hidden_parameters[l, :])
        end

        if step > g.delay_steps
            I_out = J * all_lambda[step-g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out[step, :] = broadcast(update_potential, h_out[step-1, :], I_out, [out_parameters], [g])

        next!(progress) # update progress bar
    end
    finish!(progress)


    return h, h_out, did_spike, all_lambda
end

function run_spiking_alt(network_params::ff_params_LIF; seed=nothing, show_progress::Bool=false)
    # More traditional LIF implementation with actual reset.
    # Becomes identical to original run_spiking in limit s_max ⟶ ∞ and Δt ⟶ 0
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    hidden_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    u_LIF = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    u_LIF[1, :, :] = getproperty.(hidden_parameters, :u_rest)
    
    h_out = Array{Float64}(undef, g.n_steps+1, P)
    h_out[1, :] .= out_parameters.u_rest

    all_lambda = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda[:, 1, :] = lambda_in ./ J # = λ_0/J

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(u_LIF[1, :, :]...), vcat(hidden_parameters...), g), size(u_LIF[1, :, :])) .+ 1 # from individual parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

    for l in 1:n_layers
        in_refractory_period = (1 .- last_spikes_step[l, :])*g.dt .< getproperty.(hidden_parameters[l, :], :abs)
        u_LIF[1, l, in_refractory_period] .= getproperty.(hidden_parameters[l, in_refractory_period], :u_reset)
        can_spike = (!).(in_refractory_period)
        u_LIF[1, l, can_spike] = u_LIF[1, l, can_spike] .+ eta((1 .- last_spikes_step[l, can_spike])*g.dt, u_LIF[1, l, can_spike], hidden_parameters[l, can_spike])
    end

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_in = zeros(N)
            
            if step > g.delay_steps
                I_in = J * F[l, :, :]' * all_lambda[step-g.delay_steps, l, :] # λ_1 is input layer
            end # else: I_in = 0 (holds by default)

            can_update = (step .- last_spikes_step[l, :])*g.dt .> getproperty.(hidden_parameters[l, :], :abs)
            u_LIF[step, l, can_update] = broadcast(update_potential, u_LIF[step-1, l, can_update], I_in[can_update], hidden_parameters[l, can_update], [g])
            u_LIF[step, l, (!).(can_update)] .= u_LIF[step-1, l, (!).(can_update)] 
            p_spikes[can_update] .= 1.0 .- exp.(-f(u_LIF[step, l, can_update], hidden_parameters[l, can_update])*g.dt)

            did_spike[step, l, can_update] .= rand(N)[can_update] .< p_spikes[can_update]
            last_spikes_step[l, did_spike[step, l, :]] .= step

            u_LIF[step, l, did_spike[step, l, :]] .= getproperty.(hidden_parameters[l, did_spike[step, l, :]], :u_reset) 

            all_lambda[step, l+1, :] = G[l, :, :] * did_spike[step, l, :] / g.dt / N
        end

        if step > g.delay_steps
            I_out = J * all_lambda[step-g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out[step, :] = broadcast(update_potential, h_out[step-1, :], I_out, [out_parameters], [g])

        next!(progress) # update progress bar
    end
    finish!(progress)


    return u_LIF, h_out, did_spike, all_lambda
end

function run_history_dependent_rate(network_params::ff_params_LIF; show_progress::Bool=false)
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    hidden_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    if isa(hidden_parameters[1], LIF_parameters_discrete)
        buffer_size = maximum(getproperty.(hidden_parameters, :k_max)) - 1
        step_multiplier = 1
        refractory_steps = getproperty.(hidden_parameters, :k_abs)
    else
        buffer_size = Int(maximum(getproperty.(hidden_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated (and is zero)
        step_multiplier = g.dt
        refractory_steps = round.(Int, getproperty.(hidden_parameters, :abs) / g.dt)
    end

    age_array = (1:buffer_size)*step_multiplier
    h_0 = getproperty.(hidden_parameters, :u_rest) # same shape as hidden_parameters
    r_0 = gain(h_0, hidden_parameters, g) # same shape as hidden_parameters

    Q = initialise_Q(h_0, r_0, buffer_size, hidden_parameters, g) # shape (buffer_size, n_layers, N)

    r = Array{Float64}(undef, g.n_steps + 1, n_layers, N)
    r[1, :, :] .= r_0

    h_free = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_free[1, :, :] = h_0
    h_buffer = Array{Float64}(undef, buffer_size - minimum(refractory_steps), n_layers, N)
    for i in 1:size(h_buffer,1); h_buffer[i, :, :] = copy(h_0); end

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J

    eta_array_all = eta(age_array, getproperty.(hidden_parameters, :u_reset) .+ 1.0, hidden_parameters) # unscaled, as scale is step-dependent; same shape as Q
    
    I_in = zeros(N)
    I_out = zeros(P)

    buffer_steps = collect(1:buffer_size)
    h_hat = Array{Float64}(undef, buffer_size)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc="Hist.Dep:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_in = zeros(N)

            if step > g.delay_steps
                I_in = J * F[l, :, :]' * all_lambda_r[step-g.delay_steps, l, :] # λ_1 is input layer
            end # else: I = 0 (set as default)

            # Step 1: Update potential
            h_free[step, l, :] = broadcast(update_potential, h_free[step-1, l, :], I_in, hidden_parameters[l, :], [g])

            # Step 2: Update Q distribution (see notes below)
            Q[:, l, :] = circshift(Q[:, l, :], (1, 0)) # move 1 back in time 
            Q[1, l, :] = r[step-1, l, :] # k=0 gives activity itself, no dt!
            h_buffer[:, l, :] = circshift(h_buffer[:, l, :], (1, 0)) # move 1 back in time 
            h_buffer[1, l, :] = h_free[step-1, l, :]
            
            exps_inst = exp.(-f(h_free[step, l, :], hidden_parameters[l, :])*g.dt)
            for i in 1:N
                buffer_indices = max.(1, buffer_steps .- refractory_steps[l, i]) # ones that get maxed get multiplied by infinity, so value to max to does not matter.
                h_hat .= h_buffer[buffer_indices, l, i]
                eta_hist = (h_hat[2:end] .- hidden_parameters[l, i].u_reset) .* eta_array_all[1:end-1, l, i] # from k_hat=step-buffer_size to k_hat=step-2
                eta_hist[eta_hist .== Inf] .= -Inf # Needed when h_hat < u_reset during abs. refr.; Not very elegant but works

                rhos_history = f(h_free[step-1, l, i] .+ eta_hist, hidden_parameters[l, i])
                exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Step 3: Calculate new activity
                eta_now = (h_hat .- hidden_parameters[l, i].u_reset) .* eta_array_all[:, l, i]
                eta_now[eta_now .== Inf] .= -Inf # Not very elegant but works
                rhos_now = f(h_free[step, l, i] .+ eta_now, hidden_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r[step, l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end

            all_lambda_r[step, l+1, :] = G[l, :, :] * r[step, l, :] / N
        end

        if step > g.delay_steps
            I_out = J * all_lambda_r[step-g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r[step, :] = broadcast(update_potential, h_out_r[step-1, :], I_out, [out_parameters], [g])
        
        next!(progress) # update progress bar
    end
    finish!(progress)
    
    return h_free, h_out_r, r, all_lambda_r
end


function run_ordinary_rate(network_params::ff_params_LIF; show_progress::Bool=false, tau::Number=10.0)
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    hidden_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    # Linearly interpolate the gain function of every neuron
    lerps = Array{Any}(undef, n_layers, N)
    gain_progress = Progress(N, showspeed=true, dt=max(0.1, N*n_layers*1e-5), desc="Find ϕ's:", enabled=show_progress)
    update!(gain_progress, 0)
    Threads.@threads for i in 1:N
        for layer in 1:n_layers
            gain_i = gain(DEFAULT_H_RANGE, hidden_parameters[layer, i], g)
            lerps[layer, i] = linear_interpolation(DEFAULT_H_RANGE, gain_i, extrapolation_bc = Flat()) # outside region = nearest point value
        end
        next!(gain_progress)
    end
    finish!(gain_progress)

    function gain_approx!(dest::AbstractArray, h_array::AbstractArray, lerps_array::AbstractArray)
        # for slices, dest should be a view not a copy!
        for I in eachindex(h_array)
            dest[I] = lerps_array[I](h_array[I])
        end
        return dest
    end

    h_free_r = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_free_r[1, :, :] = getproperty.(hidden_parameters, :u_rest)

    rate = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    @views gain_approx!(rate[1, :, :], h_free_r[1, :, :], lerps) # views is necessary to write in place to slice!

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J

    I = zeros(N)
    I_out = zeros(P)

    # Run network #
    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc="Ordinary:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I = zeros(N)
            
            if step > g.delay_steps
                I = J * F[l, :, :]' * all_lambda_r[step-g.delay_steps, l, :] # λ_1 is input layer
            end # else: I = 0 (set as default)

            h_free_r[step, l, :] = broadcast(update_potential, h_free_r[step-1, l, :], I, [tau], hidden_parameters[l, :], [g])
            @views gain_approx!(rate[step, l, :], h_free_r[step, l, :], lerps[l, :]) # must use views
            all_lambda_r[step, l+1, :] = G[l, :, :] * rate[step, l, :] / N
        end

        if step > g.delay_steps
            I_out = J * all_lambda_r[step-g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r[step, :] = broadcast(update_potential, h_out_r[step-1, :], I_out, [tau], [out_parameters], [g])

        next!(progress) # update progress bar
    end
    finish!(progress)


    return h_free_r, h_out_r, rate, all_lambda_r
end

function run_cascade_rate(network_params::ff_params_LIF; show_progress::Bool=false, linearisation_fraction::Number=1.0) # linearised around neurons thresholds
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    hidden_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    # Linearly interpolate the gain function of every neuron relative to their resting potential
    # i.e. lerp(0) = gain(u_rest)
    lerps = Array{Any}(undef, n_layers, N)
    Threads.@threads for i in 1:N
        for layer in 1:n_layers
            gain_i = gain(DEFAULT_H_RANGE, hidden_parameters[layer, i], g)
            lerps[layer, i] = linear_interpolation(DEFAULT_H_RANGE .- hidden_parameters[layer, i].u_rest, gain_i, extrapolation_bc = Flat()) # outside region = nearest point value
        end
    end

    function gain_approx!(dest::AbstractArray, h_array::AbstractArray, lerps_array::AbstractArray)
        # for slices, dest should be a view not a copy!
        for I in eachindex(h_array)
            dest[I] = lerps_array[I](h_array[I])
        end
        return dest
    end

    # Numerically find the linear response of every neuron
    lr_length = round(Int, 200 / g.dt) # = 200 ms
    lr_length = min(g.n_steps+1, lr_length)
    g_LR = global_parameters(
        dt = g.dt,   # ms
        T = g.dt*(lr_length-1), # ms
        delay = g.delay-g.dt # ms
    )
    dI = 0.1 # mV

    all_G_est = Array{Float64}(undef, lr_length, n_layers, N)
    LR_progress = Progress(N, showspeed=true, dt=max(0.1, N*n_layers*g_LR.n_steps*1e-7), desc=" Find LR:", enabled=show_progress)
    update!(LR_progress, 0)
    Threads.@threads for i in 1:N
        for layer in 1:n_layers
            h_LR = hidden_parameters[layer, i].u_rest + linearisation_fraction*(hidden_parameters[layer, i].theta - hidden_parameters[layer, i].u_rest) 
            all_G_est[:, layer, i] = reverse(estimate_linear_response(h_LR, dI, hidden_parameters[layer, i], g_LR)) # reverse for simplicity later
        end
        next!(LR_progress)
    end
    finish!(LR_progress)

    ###############
    # Run network #
    ###############
    
    h_free_r = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_free_r[1, :, :] .= 0 # u_rest is handled elsewhere

    rate = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    @views gain_approx!(rate[1, :, :], h_free_r[1, :, :], lerps) # views is necessary to write in place to slice!

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J
    
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc=" Cascade:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_hist = J * all_lambda_r[max(1, step-g.delay_steps+1-lr_length):step-g.delay_steps, l, :] * F[l, :, :] # shape (step-g.delay_steps, N) up to (lr_length, N)
            # h_free_r[step, l, :] = sum(I_hist .* all_G_est[max(1, lr_length-step+2):end, l, :], dims=1)[1, :] # without resting potential!
            Threads.@threads for i in 1:N
                h_free_r[step, l, i] = sum(I_hist[:, i] .* all_G_est[max(1, lr_length-step+g.delay_steps+1):end, l, i]) # without resting potential!
                rate[step, l, i] = lerps[l, i](h_free_r[step, l, i]) # h is relative to resting potential implicitly!
            end
            # rate[step, l, :] = gain_approx!(h_free_r[step, l, :], lerps[l, :]) # h is relative to resting potential implicitly!
            all_lambda_r[step, l+1, :] = G[l, :, :] * rate[step, l, :] / N
        end

        if step > g.delay_steps
            I_out = J * all_lambda_r[step-g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r[step, :] = broadcast(update_potential, h_out_r[step-1, :], I_out, [out_parameters], [g])

        next!(progress) # update progress bar
    end
    finish!(progress)

    # Overwrite input potentials based on lambda's for meaningful comparison with other models
    # h_free_r_recon = zeros(size(h_free_r)...)
    tau = hidden_parameters[1].tau_mem
    for layer in 1:n_layers
        u_rest_array = getproperty.(hidden_parameters[layer, :], :u_rest)
        h_free_r[g.delay_steps:end, layer, :] = J * lambda_to_kappa(all_lambda_r[1:end-g.delay_steps+1, layer, :], tau, g) * F[layer, :, :]
        h_free_r[:, layer, :] .+= reshape(u_rest_array, (1, N))
    end

    return h_free_r, h_out_r, rate, all_lambda_r
end