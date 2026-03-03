# Relies on functionsLIF.jl and multilayerNetworks.jl

###########
# Spiking #
###########

function run_spiking(network_params::ff_params{<:AbstractLIF}; seed=nothing, show_progress::Bool=false)
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    if n_layers == 1 && P == 1
        @warn "Warning! Make sure seed is different from parameter generation to avoid correlated initialisation!"
    end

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
    last_spikes_step = generate_last_spikes(view(h, 1, :, :), hidden_parameters, g) .+ 1 # from individual parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    for l in 1:n_layers; all_lambda[1, l+1, :] = G[l] * did_spike[1, l, :] / g.dt / N; end # Initialise first time step activity into lambda

    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

    h_hat = copy(h[1, :, :]) # h at time (t_spike + abs)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled=show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_in = zeros(N)
            
            if step > g.delay_steps
                I_in = J * F[l] * all_lambda[step-g.delay_steps, l, :] # λ_1 is input layer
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

            all_lambda[step, l+1, :] = G[l] * did_spike[step, l, :] / g.dt / N
            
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

function run_spiking_alt(network_params::ff_params{<:AbstractLIF}; seed=nothing, show_progress::Bool=false)
    # More traditional LIF implementation with actual reset.
    # Becomes identical to original run_spiking in limit s_max ⟶ ∞ and Δt ⟶ 0
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    u_LIF = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    u_LIF[1] = getproperty.(hidden_parameters, :u_rest)
    
    h_out = Array{Float64}(undef, g.n_steps+1, P)
    h_out[1, :] .= out_parameters.u_rest

    all_lambda = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda[:, 1, :] = lambda_in ./ J # = λ_0/J

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(u_LIF[1]...), vcat(hidden_parameters...), g), size(u_LIF[1])) .+ 1 # from individual parameters
    for l in 1:n_layers; all_lambda[1, l+1, :] = G[l] * did_spike[1, l, :] / g.dt / N; end # Initialise first time step activity into lambda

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

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled=show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_in = zeros(N)
            
            if step > g.delay_steps
                I_in = J * F[l] * all_lambda[step-g.delay_steps, l, :] # λ_1 is input layer
            end # else: I_in = 0 (holds by default)

            can_update = (step .- last_spikes_step[l, :])*g.dt .> getproperty.(hidden_parameters[l, :], :abs)
            u_LIF[step, l, can_update] = broadcast(update_potential, u_LIF[step-1, l, can_update], I_in[can_update], hidden_parameters[l, can_update], [g])
            u_LIF[step, l, (!).(can_update)] .= u_LIF[step-1, l, (!).(can_update)] 
            p_spikes[can_update] .= 1.0 .- exp.(-f(u_LIF[step, l, can_update], hidden_parameters[l, can_update])*g.dt)

            did_spike[step, l, can_update] .= rand(N)[can_update] .< p_spikes[can_update]
            last_spikes_step[l, did_spike[step, l, :]] .= step

            u_LIF[step, l, did_spike[step, l, :]] .= getproperty.(hidden_parameters[l, did_spike[step, l, :]], :u_reset) 

            all_lambda[step, l+1, :] = G[l] * did_spike[step, l, :] / g.dt / N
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

function run_history_dependent_rate(network_params::ff_params{<:AbstractLIF}; show_progress::Bool=false)
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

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
    h_buffer = Array{Float64}(undef, buffer_size+1 - minimum(refractory_steps), n_layers, N)  # includes h[k, k-1, ..., k-(kmax-1)+Δ]
    for i in 1:size(h_buffer,1); h_buffer[i, :, :] = copy(h_0); end

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l] * r[1, l, :] / N; end # Initialise first time step activity into lambda

    I_in = zeros(N)
    I_out = zeros(P)

    buffer_steps = collect(2:buffer_size+1)
    h_hat = Array{Float64}(undef, length(buffer_steps)) # helper scratch array

    all_exps = similar(Q) # same shape as Q
    eta_array_all = Array{Float64}(undef, buffer_size, n_layers, N)
    for I in CartesianIndices((n_layers, N))
        eta_array_all[:, I] = eta(age_array, hidden_parameters[I].u_reset + 1, hidden_parameters[I]) # h0=u_reset+1 gives unscaled exponential kernel
        eta_now = (h_free[1, I] - hidden_parameters[I].u_reset) .* eta_array_all[:, I]
        eta_now[eta_now .== Inf] .= -Inf
        rhos = f(h_free[1, I] .+ eta_now, hidden_parameters[I])
        all_exps[:, I] .= exp.(-rhos .* g.dt)
    end

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc="Hist.Dep:", enabled=show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_in = zeros(N)

            if step > g.delay_steps
                I_in = J * F[l] * all_lambda_r[step-g.delay_steps, l, :] # λ_1 is input layer
            end # else: I = 0 (set as default)

            # Step 1: Update potential
            h_free[step, l, :] = broadcast(update_potential, h_free[step-1, l, :], I_in, hidden_parameters[l, :], [g])

            shift_first_dimension!(view(Q, :, l, :), 1) # move Q buffer back one in time
            @views copy!(Q[1, l, :], r[step-1, l, :]) # k=0 gives activity itself, no dt!
            shift_first_dimension!(view(h_buffer, :, l, :), 1) # move 1 back in time 
            @views copy!(h_buffer[1, l, :], h_free[step, l, :]) # current potential also goes in buffer!
            
            exps_inst = exp.(-f(h_free[step, l, :], hidden_parameters[l, :])*g.dt)
            for i in 1:N
                # Step 2: Update Q distribution (see notes below)
                Q[2:end, l, i] .*= all_exps[1:end-1, l, i]

                # Step 3: Calculate new activity
                buffer_indices = max.(1, buffer_steps .- refractory_steps[l, i]) # entries 1, ..., Δ-1 are dummy that get multiplied by -Inf
                
                h_hat .= h_buffer[buffer_indices, l, i]
                eta_now = (h_hat .- hidden_parameters[l, i].u_reset) .* eta_array_all[:, l, i]
                eta_now[eta_now .== Inf] .= -Inf # Not very elegant but works
                rhos_now = f(h_free[step, l, i] .+ eta_now, hidden_parameters[l, i])
                all_exps[:, l, i] .= exp.(-rhos_now .* g.dt)
                r[step, l, i] = ((1 - exps_inst[i])/g.dt) - sum((all_exps[:, l, i] .- exps_inst[i]) .* Q[:, l, i])
            end

            all_lambda_r[step, l+1, :] = G[l] * r[step, l, :] / N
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
#####################
# Q update schedule #
#####################
# Q only contains history. Current time step is contained in rho(t|t_hat) in front.
# While it may look like it sometimes includes current or future step (e.g. h[step-2+Δ] for Δ>2)
# all these values get multiplied by -Inf = eta(k) k<Δ. Only values h[step-1] and earlier can affect Q.
# buffer_size = k_max - 1
#
# Q = shift(Q)
# Q[1] = r[step-1]
# Q[2] *= exp(-f(h_free[step-1] + (h_free[step-2+Δ] - u_reset)*eta(1))*g.dt)
# Q[3] *= exp(-f(h_free[step-1] + (h_free[step-3+Δ] - u_reset)*eta(2))*g.dt)
# ...
# Q[buffer_size] *= exp(-f(h_free[step-1] + (h_free[step-buffer_size+Δ] - u_reset)*eta(buffer_size-1))*g.dt)
######