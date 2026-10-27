# Relies on functionsSRM0.jl and multilayerNetworks.jl

###################
# Spiking network #
###################

function run_spiking(network_params::ff_params{SRM0}; seed=nothing, show_progress::Bool=false)
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    if n_layers == 1 && P == 1
        @warn "Warning! Make sure seed is different from parameter generation to avoid correlated initialisation!"
    end

    h = Array{Float64}(undef, g.n_steps+1, n_layers, N) # Input potential of all hidden neurons
    h[1, :, :] = getproperty.(hidden_parameters, :u_rest)

    h_out = Array{Float64}(undef, g.n_steps+1, P) # Input potential of all output neurons
    h_out[1, :] .= out_parameters.u_rest

    all_lambda = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda[:, 1, :] = lambda_in ./ J # = λ_0/J

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(view(h, 1, :, :), hidden_parameters, g) .+ 1 # from individual parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    for l in 1:n_layers; all_lambda[1, l+1, :] = G[l] * did_spike[1, l, :] / g.dt / N; end # Initialise first time step activity into lambda

    # Helper arrays
    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled=show_progress)
    @inbounds for step in 2:g.n_steps+1
        for l in 1:n_layers

            if step > g.delay_steps
                mul!(I_in, F[l], view(all_lambda, step-g.delay_steps, l, :)) # λ_1 is input layer
                I_in .*= J
            else
                I_in .= 0
            end

            @views broadcast!(update_potential, h[step, l, :], h[step-1, l, :], I_in, hidden_parameters[l, :], g)
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, hidden_parameters[l, :]) .+ h[step, l, :], hidden_parameters[l, :])*g.dt)

            did_spike[step, l, :] = rand(N) .< p_spikes
            last_spikes_step[l, did_spike[step, l, :]] .= step

            @views mul!(all_lambda[step, l+1, :], G[l], did_spike[step, l, :])
            all_lambda[step, l+1, :] ./= (N*g.dt)
            # all_lambda[step, l+1, :] = G[l] * did_spike[step, l, :] / g.dt / N
        end

        if step > g.delay_steps
            @views copy!(I_out, all_lambda[step-g.delay_steps, end, :])
            I_out .*= J * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        @views broadcast!(update_potential, h_out[step, :], h_out[step-1, :], I_out, out_parameters, g)

        next!(progress) # update progress bar
    end
    finish!(progress)


    return h, h_out, did_spike, all_lambda
end


function run_spiking_hazard(network_params::ff_params{SRM0}; seed=nothing, show_progress::Bool=false)
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    if n_layers == 1 && P == 1
        @warn "Warning! Make sure seed is different from parameter generation to avoid correlated initialisation!"
    end

    h = Array{Float64}(undef, g.n_steps+1, n_layers, N) # Input potential of all hidden neurons
    h[1, :, :] = getproperty.(hidden_parameters, :u_rest)

    h_out = Array{Float64}(undef, g.n_steps+1, P) # Input potential of all output neurons
    h_out[1, :] .= out_parameters.u_rest

    all_lambda = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda[:, 1, :] = lambda_in ./ J # = λ_0/J

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(view(h, 1, :, :), hidden_parameters, g) .+ 1 # from individual parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    for l in 1:n_layers; all_lambda[1, l+1, :] = G[l] * did_spike[1, l, :] / g.dt / N; end # Initialise first time step activity into lambda

    # Helper arrays
    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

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

    hazards = Array{Float64}(undef, g.n_steps+1, n_layers, N) # Spiking probability / dt
    @views gain_approx!(hazards[1, :, :], h[1, :, :], lerps)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled=show_progress)
    @inbounds for step in 2:g.n_steps+1
        for l in 1:n_layers

            if step > g.delay_steps
                mul!(I_in, F[l], view(all_lambda, step-g.delay_steps, l, :)) # λ_1 is input layer
                I_in .*= J
            else
                I_in .= 0
            end

            @views broadcast!(update_potential, h[step, l, :], h[step-1, l, :], I_in, hidden_parameters[l, :], g)
            # @views gain_approx!(hazards[step, l, :], h[step, l, :], lerps[l, :])
            # @views p_spikes .= 1.0 .- exp.(-hazards[step, l, :]*g.dt)

            
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, hidden_parameters[l, :]) .+ h[step, l, :], hidden_parameters[l, :])*g.dt)
            hazards[step, l, :] .= p_spikes / g.dt
    
            did_spike[step, l, :] = rand(N) .< p_spikes
            last_spikes_step[l, did_spike[step, l, :]] .= step

            @views mul!(all_lambda[step, l+1, :], G[l], did_spike[step, l, :])
            all_lambda[step, l+1, :] ./= (N*g.dt)
            # all_lambda[step, l+1, :] = G[l] * did_spike[step, l, :] / g.dt / N
        end

        if step > g.delay_steps
            @views copy!(I_out, all_lambda[step-g.delay_steps, end, :])
            I_out .*= J * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        @views broadcast!(update_potential, h_out[step, :], h_out[step-1, :], I_out, out_parameters, g)

        next!(progress) # update progress bar
    end
    finish!(progress)


    return h, h_out, did_spike, all_lambda, hazards
end


##########################
# History-Dependent Rate #
##########################

# Significantly optimised HDR; See below for older implementation
function run_history_dependent_rate(network_params::ff_params{SRM0}; show_progress::Bool=false)
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    buffer_size = Int(maximum(getproperty.(hidden_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt
    h_0 = getproperty.(hidden_parameters, :u_rest) # same shape as hidden_parameters
    r_0 = gain(h_0, hidden_parameters, g) # same shape as hidden_parameters

    Q = initialise_Q(h_0, r_0, buffer_size, hidden_parameters, g) # shape (buffer_size, n_layers, N)

    r = Array{Float64}(undef, g.n_steps + 1, n_layers, N)
    r[1, :, :] .= r_0

    h_r = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_r[1, :, :] = h_0

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l] * r[1, l, :] / N; end # Initialise first time step activity into lambda

    I_in = zeros(n_layers, N)
    I_out = zeros(P)

    # Reformat some arrays into more efficient shape
    lambdas = [copy(transpose(all_lambda_r[:, l, :])) for l in 1:n_layers+1] # shape (n_layers+1, (P, T))

    # scratch arrays
    all_exps = similar(Q) # same shape as Q
    eta_array_all = Array{Float64}(undef, buffer_size, n_layers, N)
    for I in CartesianIndices(Base.tail(size(all_exps)))
        eta_array_all[:, I] = eta(age_array, hidden_parameters[I])
        rhos = f(h_r[1, I] .+ eta_array_all[:, I], hidden_parameters[I])
        all_exps[:, I] .= exp.(-rhos .* g.dt)
    end

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc="Hist.Dep:", enabled=show_progress)
    for step in 2:g.n_steps+1
        # Get synaptic input per layer
        @inbounds for l in 1:n_layers
            if step > g.delay_steps
                mul!(view(I_in, l, :), F[l], view(lambdas[l], :, step-g.delay_steps)) # λ_1 is input layer
                @views I_in[l, :] .*= J
            else
                @views I_in[l, :] .= 0
            end
        end
        
        # Shift buffer per neuron
        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        copy!(view(Q, 1, :, :), view(r, step-1, :, :)) # k=0 gives activity itself, no dt!

        # Per-neuron update
        @inbounds Threads.@threads for I in CartesianIndices((n_layers, N))
            # Update potential
            h_r[step, I] = update_potential(h_r[step-1, I], I_in[I], hidden_parameters[I], g)
            
            # Update buffer based on h[step-1]
            @views Q[2:end, I] .*= all_exps[1:end-1, I]

            # Calculate new activity
            sQ = 0.0
            exp_inst = exp(-f(h_r[step, I], hidden_parameters[I]) * g.dt)
            @inbounds @simd for k in 1:buffer_size
                all_exps[k, I] = exp(-f(h_r[step, I] + eta_array_all[k, I], hidden_parameters[I]) * g.dt)
            end
            @inbounds @simd for k in 1:buffer_size
                sQ += (all_exps[k, I] - exp_inst) * Q[k, I]
            end

            r[step, I] = ((1 - exp_inst)/g.dt) - sQ
        end

        # Project activity to lambda space
        @inbounds for l in 1:n_layers
            @views mul!(lambdas[l+1][:, step], G[l], r[step, l, :])
            @views lambdas[l+1][:, step] ./= N
        end

        # Output neurons update
        if step > g.delay_steps
            @views copy!(I_out, lambdas[end][:, step-g.delay_steps])
            I_out .*= J * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end # I_out=0 default
        @views broadcast!(update_potential, h_out_r[step, :], h_out_r[step-1, :], I_out, out_parameters, g)
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    # Reformat lambdas back into common shape
    for l in 1:n_layers+1
        @views copy!(all_lambda_r[:, l, :], transpose(lambdas[l]))
    end
    
    return h_r, h_out_r, r, all_lambda_r
end
#####################
# Q update schedule #
#####################
# Q only contains history. Current time step is contained in rho(t|t_hat) in front.
# buffer_size = k_max - 1
#
# Q = shift(Q)
# Q[1] = r[step-1]
# Q[2] *= exp(-f(eta(1) + h_free[step-1])*g.dt)
# Q[3] *= exp(-f(eta(2) + h_free[step-1])*g.dt)
# ...
# Q[buffer_size] *= exp(-f(eta(buffer_size-1) + h_free[step-1])*g.dt)
######


# NOTE: quite unoptimised but more intelligible
function run_history_dependent_rate_old(network_params::ff_params{SRM0}; show_progress::Bool=false)
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    buffer_size = Int(maximum(getproperty.(hidden_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max)=0 so not needed
    # if buffer_size > s_max for some neurons this is no problem as relevant eta will be 0 anyway (in theory)
    age_array = (1:buffer_size)*g.dt
    h_0 = getproperty.(hidden_parameters, :u_rest) # same shape as hidden_parameters
    r_0 = gain(h_0, hidden_parameters, g) # same shape as hidden_parameters

    Q = initialise_Q(h_0, r_0, buffer_size, hidden_parameters, g) # shape (buffer_size, n_layers, N): s of Δt to (k_max-1)Δt

    r = Array{Float64}(undef, g.n_steps + 1, n_layers, N)
    r[1, :, :] .= r_0

    h_r = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_r[1, :, :] = h_0

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l] * r[1, l, :] / N; end # Initialise first time step activity into lambda

    eta_array_all = eta(age_array, hidden_parameters) # same shape as Q
    # exp_eta_all = exp.(eta_array_all ./ permutedims(stack([getproperty.(hidden_parameters, :delta)]), (3, 1, 2))) # same shape as Q
    # NOTE: This optimisation may only be done when f is pure exponential, without limit
    # With limit (which is better for numerical reasons) the product cannot be easily split anymore

    I_in = zeros(N)
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc="Hist.Dep:", enabled=show_progress)
    for step in 2:g.n_steps+1
        # Shift buffer
        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        copy!(view(Q, 1, :, :), view(r, step-1, :, :)) # k=0 gives activity itself, no dt!

        for l in 1:n_layers
            if step > g.delay_steps
                mul!(I_in, F[l], view(all_lambda_r, step-g.delay_steps, l, :)) # λ_1 is input layer
                I_in .*= J
            else
                I_in .= 0
            end

            # Update potential
            @views broadcast!(update_potential, h_r[step, l, :], h_r[step-1, l, :], I_in, hidden_parameters[l, :], g)
            
            @views exps_inst = exp.(-f(h_r[step, l, :], hidden_parameters[l, :]) .* g.dt)
            Threads.@threads for i in 1:N
                # Update buffer
                rhos_history = f(h_r[step-1, l, i] .+ eta_array_all[1:end-1, l, i], hidden_parameters[l, i])
                exps_history = exp.(-rhos_history .* g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Calculate new activity
                rhos_now = f(h_r[step, l, i] .+ eta_array_all[:, l, i], hidden_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r[step, l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end

            @views mul!(all_lambda_r[step, l+1, :], G[l], r[step, l, :])
            all_lambda_r[step, l+1, :] ./= N
        end

        if step > g.delay_steps
            @views copy!(I_out, all_lambda_r[step-g.delay_steps, end, :])
            I_out .*= J * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        @views broadcast!(update_potential, h_out_r[step, :], h_out_r[step-1, :], I_out, out_parameters, g)
        
        next!(progress) # update progress bar
    end
    finish!(progress)
    
    return h_r, h_out_r, r, all_lambda_r
end


# HDR for ISI estimation
function run_history_dependent_rate_ISI(network_params::ff_params{SRM0}; show_progress::Bool=false)
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    buffer_size = Int(maximum(getproperty.(hidden_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt
    h_0 = getproperty.(hidden_parameters, :u_rest) # same shape as hidden_parameters
    r_0 = gain(h_0, hidden_parameters, g) # same shape as hidden_parameters

    Q = initialise_Q(h_0, r_0, buffer_size, hidden_parameters, g) # shape (buffer_size, n_layers, N)
    ISIs = zeros(size(Q))

    r = Array{Float64}(undef, g.n_steps + 1, n_layers, N)
    r[1, :, :] .= r_0

    h_r = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_r[1, :, :] = h_0

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l] * r[1, l, :] / N; end # Initialise first time step activity into lambda

    I_in = zeros(n_layers, N)
    I_out = zeros(P)

    # Reformat some arrays into more efficient shape
    lambdas = [copy(transpose(all_lambda_r[:, l, :])) for l in 1:n_layers+1] # shape (n_layers+1, (P, T))

    # scratch arrays
    all_exps = similar(Q) # same shape as Q
    eta_array_all = Array{Float64}(undef, buffer_size, n_layers, N)
    for I in CartesianIndices(Base.tail(size(all_exps)))
        eta_array_all[:, I] = eta(age_array, hidden_parameters[I])
        rhos = f(h_r[1, I] .+ eta_array_all[:, I], hidden_parameters[I])
        all_exps[:, I] .= exp.(-rhos .* g.dt)
    end

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc="Hist.Dep:", enabled=show_progress)
    for step in 2:g.n_steps+1
        # Get synaptic input per layer
        @inbounds for l in 1:n_layers
            if step > g.delay_steps
                mul!(view(I_in, l, :), F[l], view(lambdas[l], :, step-g.delay_steps)) # λ_1 is input layer
                @views I_in[l, :] .*= J
            else
                @views I_in[l, :] .= 0
            end
        end
        
        # Shift buffer per neuron
        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        copy!(view(Q, 1, :, :), view(r, step-1, :, :)) # k=0 gives activity itself, no dt!

        s_range = 1:min(buffer_size, step-1) # buffer_size = k_max-1

        # Per-neuron update
        @inbounds Threads.@threads for I in CartesianIndices((n_layers, N))
            # Update potential
            h_r[step, I] = update_potential(h_r[step-1, I], I_in[I], hidden_parameters[I], g)
            
            # Update buffer based on h[step-1]
            @views Q[2:end, I] .*= all_exps[1:end-1, I]

            # Calculate new activity
            sQ = 0.0
            exp_inst = exp(-f(h_r[step, I], hidden_parameters[I]) * g.dt)
            @inbounds @simd for k in 1:buffer_size
                all_exps[k, I] = exp(-f(h_r[step, I] + eta_array_all[k, I], hidden_parameters[I]) * g.dt)
            end
            @inbounds @simd for k in 1:buffer_size
                sQ += (all_exps[k, I] - exp_inst) * Q[k, I]
            end
            r[step, I] = ((1 - exp_inst)/g.dt) - sQ

            # Addition: Compute expected ISIs
            @inbounds @simd for s in s_range
                ISIs[s, I] += (1 - all_exps[s, I]) * Q[s, I]
            end
        end

        # Project activity to lambda space
        @inbounds for l in 1:n_layers
            @views mul!(lambdas[l+1][:, step], G[l], r[step, l, :])
            @views lambdas[l+1][:, step] ./= N
        end

        # Output neurons update
        if step > g.delay_steps
            @views copy!(I_out, lambdas[end][:, step-g.delay_steps])
            I_out .*= J * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end # I_out=0 default
        @views broadcast!(update_potential, h_out_r[step, :], h_out_r[step-1, :], I_out, out_parameters, g)
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    # Reformat lambdas back into common shape
    for l in 1:n_layers+1
        @views copy!(all_lambda_r[:, l, :], transpose(lambdas[l]))
    end

    # Normalise ISIs based on expected number of intervals
    # NOTE: larger intervals get less datapoints by design. This computes the density E(n_k) / E(sum_k n_k) rather than E(n_k / sum_k n_k)
    @inbounds @simd for I in CartesianIndices((n_layers, N))
        ISIs[:, I] ./= sum(view(r, :, I)) - (1/g.dt) # -1/dt as #intervals = #spikes-1
    end
    
    return h_r, h_out_r, r, all_lambda_r, ISIs
end