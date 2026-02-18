# Relies on functionsSRM0.jl and multilayerNetworks.jl

######################
# Network parameters #
######################

function generate_ff_params_SRM0_tau(N::Int, P::Int, tau_eta::Float64, n_layers::Int, lambda_in::AbstractArray; homogeneous_parameters=nothing, hidden_parameters=nothing, α::Number=1, J::Number=1, g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, seed=nothing)
    # For preset refractory time constant tau_eta
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    
    all_parameters = Array{SRM0_parameters}(undef, n_layers, N)
    out_parameters = SRM0_parameters(u_rest=0.0)

    if isnothing(hidden_parameters) && isnothing(homogeneous_parameters)    
        # Define distributions to sample parameters from
        abs_dist = Truncated(Normal(5, 1), 3, 10)
        u_rest_dist = Truncated(Normal(10, 3), 0, 15)
        delta_dist = Truncated(Normal(4, 0.75), 0.75, 5)
        theta_dist = Truncated(Normal(22, 1), 20, 30)
        rho_0_dist = Truncated(Normal(1, 0.25), 0.5, 1.5)

        ref_eta_0 = 20.0 # mV
        ref_tau_eta = 20.0 # ms

        eta_0 = ref_eta_0 * (ref_tau_eta / tau_eta)

        for l in 1:n_layers
            for i in 1:N
                all_parameters[l, i] = SRM0_parameters(abs = rand(abs_dist), u_rest = rand(u_rest_dist), delta = rand(delta_dist),
                                                         theta = rand(theta_dist), rho_0 = rand(rho_0_dist), tau_eta=tau_eta, eta_0=eta_0, s_max = 80.0)
            end
        end
    elseif isnothing(homogeneous_parameters) 
        all_parameters = hidden_parameters
    else
        fill!(all_parameters, homogeneous_parameters)
    end

    if !isnothing(seed) # reset seed such that first layer embedding is independent of N for same seed
        Random.seed!(seed)
    end

    # Connectivity
    F = Array{Float64}(undef, n_layers, P, N)
    G = Array{Float64}(undef, n_layers, P, N)
    for l in 1:n_layers
        F_l = generate_patterns(P, N)
        G[l, :, :] = F_l # Recoding
        F[l, :, :] = F_l
    end

    # Scale weights based on parameters
    b = mean(G, dims=3)[:, :, 1]
    c = Array{Float64}(undef, n_layers, P)
    for layer in 1:n_layers
        for m in 1:P
            if P ≥ 2
                G[layer, m, :] .-= (sum(b[layer, :]) - b[layer, m]) / (P-1) # subract mean of patterns ν ≠ μ
            end
            gains = gain(getproperty.(all_parameters[layer, :], :u_rest) .+ α * F[layer, m, :], all_parameters[layer, :], g)
            c[layer, m] = (mean(F[layer, m, :] .* gains) - b[layer, m]*mean(gains)) / α
            G[layer, m, :] ./= c[layer, m]
        end
    end
    all(c .> 0) || throw(ArgumentError("Normalisation error! Try increasing N"))

    lambda_in_scaled = α * copy(lambda_in)

    return ff_params{SRM0_parameters}(F, G, J, lambda_in_scaled, all_parameters, out_parameters, g)
end

##################
# Spiking and GR #
##################

function run_spiking_vs_history_dependent_rate_online(network_params::ff_params{SRM0}; seed=nothing, show_progress::Bool=false)
    # runs both the spiking network and the rate network simultaneously without storing trajectories
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    all_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    ############################
    # Spike network parameters #
    h_s_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_s_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    all_lambda_s_current = zeros(n_layers+1, P)
    all_lambda_s_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(h_s_current...), vcat(all_parameters...), g), size(h_s_current)) .+ 1 # from individual parameters

    p_spikes = Array{Float64}(undef, N)
    did_spike = Array{Bool}(undef, N)
    I_in_s = zeros(N)
    I_out_s = zeros(P)

    ###################
    # Rate parameters #
    buffer_size = Int(maximum(getproperty.(all_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt

    h_r_prev = copy(h_s_current) # Float64; (n_layers, N)
    h_r_current = copy(h_s_current)
    h_out_r_current = copy(h_out_s_current)

    r_current = gain(h_r_current, all_parameters, g) # Float64; (n_layers, N)

    all_lambda_r_current = copy(all_lambda_s_current)
    all_lambda_r_buffer = copy(all_lambda_s_buffer) 

    Q = initialise_Q(h_r_current, r_current, buffer_size, all_parameters, g) # shape (buffer_size, n_layers, N)

    eta_array_all = eta(age_array, all_parameters) # same shape as Q
    I_in_r = zeros(N)
    I_out_r = zeros(P)

    ####################
    # NMSE calculation #

    MSE_total_r = map(copy, fill(KahanMean(), n_layers, N)) # KahanMean is slightly more accurate online calculation of Mean (generally)
    normalisation_consts = map(copy, fill(KahanVariance(), n_layers, N)) # variance includes mean as estimate
    FRs = map(copy, fill(KahanMean(), n_layers, N))
    FRgr = map(copy, fill(KahanMean(), n_layers, N))

    # idem for out potential
    MSE_total_out_r = map(copy, fill(KahanMean(), P))
    normalisation_consts_out = map(copy, fill(KahanVariance(), P))

    # initialise for step 1
    fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
    fit!.(normalisation_consts, h_s_current)
    # no fit for FRs as this is not initialised at step 1

    # idem for out potential
    fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
    fit!.(normalisation_consts_out, h_out_s_current)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled=show_progress)
    for step in 2:g.n_steps+1
        ##########################
        # Spiking network update #

        # update buffer
        shift_first_dimension!(all_lambda_s_buffer, 1) # move 1 back in time 
        all_lambda_s_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_s_buffer[1, 2:end, :] .= all_lambda_s_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers            
            if step > g.delay_steps
                I_in_s = J * F[l, :, :]' * all_lambda_s_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_s .= 0
            end

            h_s_current[l, :] = broadcast(update_potential, h_s_current[l, :], I_in_s, all_parameters[l, :], [g])
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, all_parameters[l, :]) .+ h_s_current[l, :], all_parameters[l, :])*g.dt)

            did_spike .= rand(N) .< p_spikes
            last_spikes_step[l, did_spike] .= step

            all_lambda_s_current[l+1, :] = G[l, :, :] * did_spike / g.dt / N

            # spiking FR is fit per layer as `did_spike` is a shared temporary array
            fit!.(view(FRs, l, :), did_spike)
        end

        if step > g.delay_steps
            I_out_s = J * all_lambda_s_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_s_current = broadcast(update_potential, h_out_s_current, I_out_s, [out_parameters], [g])

        #######################
        # Rate network update #
        
        # update buffers
        shift_first_dimension!(all_lambda_r_buffer, 1) # move 1 back in time 
        all_lambda_r_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_r_buffer[1, 2:end, :] .= all_lambda_r_current[2:end, :] # all other layers

        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        Q[1, :, :] = copy(r_current) # k=0 gives activity itself, no dt! (called r_current but is actually r of previous step)

        # update neurons
        for l in 1:n_layers
            if step > g.delay_steps
                I_in_r = J * F[l, :, :]' * all_lambda_r_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_r .= 0
            end

            # Step 1: Update potential
            h_r_current[l, :] = broadcast(update_potential, h_r_current[l, :], I_in_r, all_parameters[l, :], [g])
            
            # Step 2: Update Q
            exps_inst = exp.(-f(h_r_current[l, :], all_parameters[l, :])*g.dt)
            Threads.@threads for i in 1:N
                rhos_history = f(h_r_prev[l, i] .+ eta_array_all[1:end-1, l, i], all_parameters[l, i])
                exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Step 3: Calculate new activity
                rhos_now = f(h_r_current[l, i] .+ eta_array_all[:, l, i], all_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r_current[l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end

            all_lambda_r_current[l+1, :] = G[l, :, :] * r_current[l, :] / N
        end
        h_r_prev = copy(h_r_current)

        if step > g.delay_steps
            I_out_r = J * all_lambda_r_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r_current = broadcast(update_potential, h_out_r_current, I_out_r, [out_parameters], [g])

        ##########################
        # Update MSE calculation #
        ##########################
        # online update of mean and variance across time
        fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
        fit!.(normalisation_consts, h_s_current)

        # idem for out potential
        fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
        fit!.(normalisation_consts_out, h_out_s_current)
        
        fit!.(FRgr, r_current)
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    normalisation_consts = var.(normalisation_consts) * (g.n_steps/(g.n_steps+1)) # make variance unbiased (important to follow NMSE def!)
    normalisation_consts_out = var.(normalisation_consts_out) * (g.n_steps/(g.n_steps+1))

    # It has been verified that h_s_current is EXACTLY identical to h_s[end, :, :] from original implementation. Idem for h_r and both h_out
    # The NMSE on the other hand does have tiny differences (O(1e-16)) due to numerical imprecisions

    MSE_total_r = mean.(MSE_total_r)
    MSE_total_out_r = mean.(MSE_total_out_r)
    # NMSE = MSE ./ normalisation_consts (for neuron-wise normalisation)

    FRs = mean.(FRs) ./ g.dt
    FRgr = mean.(FRgr)

    return MSE_total_r, MSE_total_out_r, FRs, FRgr, normalisation_consts, normalisation_consts_out
end
#####################
# Q update schedule #
#####################
# Q only contains history. Current time step is contained in rho(t|t_hat) in front.
# buffer_size = k_max - 1
#
# Q = shift(Q)
# Q[1] = r[step-1]
# Q[2] *= exp(-f(eta(1) + h_r[step-1])*g.dt)
# Q[3] *= exp(-f(eta(2) + h_r[step-1])*g.dt)
# ...
# Q[buffer_size] *= exp(-f(eta(buffer_size-1) + h_r[step-1])*g.dt)
######



##########################
# Spiking and HDR and OR #
##########################

function run_spiking_vs_history_dependent_rate_vs_ordinary_rate_online(network_params::ff_params{SRM0}; seed=nothing, show_progress::Bool=false, tau::Number=10.0)
    # runs both the spiking network and the rate network simultaneously without storing trajectories
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    all_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    ############################
    # Spike network parameters #

    h_s_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_s_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    all_lambda_s_current = zeros(n_layers+1, P)
    all_lambda_s_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(h_s_current...), vcat(all_parameters...), g), size(h_s_current)) .+ 1 # from individual parameters

    p_spikes = Array{Float64}(undef, N)
    did_spike = Array{Bool}(undef, N)
    I_in_s = zeros(N)
    I_out_s = zeros(P)

    #####################################
    # History-Dependent Rate parameters #
    buffer_size = Int(maximum(getproperty.(all_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt

    h_r_prev = copy(h_s_current) # Float64; (n_layers, N)
    h_r_current = copy(h_s_current)
    h_out_r_current = copy(h_out_s_current)

    r_current = gain(h_r_current, all_parameters, g) # Float64; (n_layers, N)

    all_lambda_r_current = copy(all_lambda_s_current)
    all_lambda_r_buffer = copy(all_lambda_s_buffer) 

    Q = initialise_Q(h_r_current, r_current, buffer_size, all_parameters, g) # shape (buffer_size, n_layers, N)

    eta_array_all = eta(age_array, all_parameters) # same shape as Q
    I_in_r = zeros(N)
    I_out_r = zeros(P)

    
    ############################
    # Ordinary Rate parameters #
    # both naive (OR) and optimised (ORO)
    h_cr_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_cr_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)
    h_cro_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_cro_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    # Linearly interpolate the gain function of every neuron
    lerps = Array{Any}(undef, n_layers, N)
    gain_progress = Progress(N, showspeed=true, dt=max(0.1, N*n_layers*1e-5), desc="Find ϕ's:", enabled=show_progress)
    update!(gain_progress, 0)
    Threads.@threads for i in 1:N
        for layer in 1:n_layers
            gain_i = gain(DEFAULT_H_RANGE, all_parameters[layer, i], g)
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

    cr_current = similar(h_cr_current)
    @views gain_approx!(cr_current, h_cr_current, lerps) # views is necessary to write in place to slice!

    all_lambda_cr_current = zeros(n_layers+1, P)
    all_lambda_cr_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    I_in_cr = zeros(N)
    I_out_cr = zeros(P)

    cro_current = similar(h_cro_current)
    @views gain_approx!(cro_current, h_cro_current, lerps) # views is necessary to write in place to slice!

    all_lambda_cro_current = zeros(n_layers+1, P)
    all_lambda_cro_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    I_in_cro = zeros(N)
    I_out_cro = zeros(P)

    ####################
    # NMSE calculation #

    MSE_total_r = map(copy, fill(KahanMean(), n_layers, N)) # KahanMean is slightly more accurate online calculation of Mean (generally)
    MSE_total_cr = map(copy, fill(KahanMean(), n_layers, N))
    MSE_total_cro = map(copy, fill(KahanMean(), n_layers, N))
    normalisation_consts = map(copy, fill(KahanVariance(), n_layers, N)) # variance includes mean as estimate

    FRs = map(copy, fill(KahanMean(), n_layers, N))
    FRgr = map(copy, fill(KahanMean(), n_layers, N))
    FRcr = map(copy, fill(KahanMean(), n_layers, N))
    FRcro = map(copy, fill(KahanMean(), n_layers, N))

    # idem for out potential
    MSE_total_out_r = map(copy, fill(KahanMean(), P))
    MSE_total_out_cr = map(copy, fill(KahanMean(), P))
    MSE_total_out_cro = map(copy, fill(KahanMean(), P))
    normalisation_consts_out = map(copy, fill(KahanVariance(), P))

    # initialise for step 1
    fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
    fit!.(MSE_total_cr, (h_cr_current .- h_s_current).^2)
    fit!.(MSE_total_cro, (h_cro_current .- h_s_current).^2)

    fit!.(normalisation_consts, h_s_current)
    # no fit for FRs as this is not initialised at step 1

    # idem for out potential
    fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
    fit!.(MSE_total_out_cr, (h_out_cr_current .- h_out_s_current).^2)
    fit!.(MSE_total_out_cro, (h_out_cro_current .- h_out_s_current).^2)

    fit!.(normalisation_consts_out, h_out_s_current)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc="All networks:", enabled=show_progress)
    for step in 2:g.n_steps+1
        ##########################
        # Spiking network update #

        # update buffer
        shift_first_dimension!(all_lambda_s_buffer, 1) # move 1 back in time 
        all_lambda_s_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_s_buffer[1, 2:end, :] .= all_lambda_s_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers            
            if step > g.delay_steps
                I_in_s = J * F[l, :, :]' * all_lambda_s_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_s .= 0
            end

            h_s_current[l, :] = broadcast(update_potential, h_s_current[l, :], I_in_s, all_parameters[l, :], [g])
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, all_parameters[l, :]) .+ h_s_current[l, :], all_parameters[l, :])*g.dt)

            did_spike .= rand(N) .< p_spikes
            last_spikes_step[l, did_spike] .= step

            all_lambda_s_current[l+1, :] = G[l, :, :] * did_spike / g.dt / N
            
            # spiking FR is fit per layer as `did_spike` is a shared temporary array
            fit!.(view(FRs, l, :), did_spike)
        end

        if step > g.delay_steps
            I_out_s = J * all_lambda_s_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_s_current = broadcast(update_potential, h_out_s_current, I_out_s, [out_parameters], [g])

        ##########################
        # HD Rate network update #
        
        # update buffers
        shift_first_dimension!(all_lambda_r_buffer, 1) # move 1 back in time 
        all_lambda_r_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_r_buffer[1, 2:end, :] .= all_lambda_r_current[2:end, :] # all other layers

        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        Q[1, :, :] = copy(r_current) # k=0 gives activity itself, no dt! (called r_current but is actually r of previous step)

        # update neurons
        for l in 1:n_layers
            if step > g.delay_steps
                I_in_r = J * F[l, :, :]' * all_lambda_r_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_r .= 0
            end

            # Step 1: Update potential
            h_r_current[l, :] = broadcast(update_potential, h_r_current[l, :], I_in_r, all_parameters[l, :], [g])
            
            # Step 2: Update Q
            exps_inst = exp.(-f(h_r_current[l, :], all_parameters[l, :])*g.dt)
            Threads.@threads for i in 1:N
                rhos_history = f(h_r_prev[l, i] .+ eta_array_all[1:end-1, l, i], all_parameters[l, i])
                exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Step 3: Calculate new activity
                rhos_now = f(h_r_current[l, i] .+ eta_array_all[:, l, i], all_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r_current[l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end

            all_lambda_r_current[l+1, :] = G[l, :, :] * r_current[l, :] / N
        end
        h_r_prev = copy(h_r_current)

        if step > g.delay_steps
            I_out_r = J * all_lambda_r_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r_current = broadcast(update_potential, h_out_r_current, I_out_r, [out_parameters], [g])

        ############################
        # Conventional rate update #
        # naive

        # update buffer
        shift_first_dimension!(all_lambda_cr_buffer, 1) # move 1 back in time 
        all_lambda_cr_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_cr_buffer[1, 2:end, :] .= all_lambda_cr_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers            
            if step > g.delay_steps
                I_in_cr = J * F[l, :, :]' * all_lambda_cr_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_cr .= 0
            end

            h_cr_current[l, :] = broadcast(update_potential, h_cr_current[l, :], I_in_cr, all_parameters[l, :], [g])
            @views gain_approx!(cr_current[l, :], h_cr_current[l, :], lerps[l, :]) # must use views!

            all_lambda_cr_current[l+1, :] = G[l, :, :] * cr_current[l, :] / N
        end

        if step > g.delay_steps
            I_out_cr = J * all_lambda_cr_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_cr_current = broadcast(update_potential, h_out_cr_current, I_out_cr, [out_parameters], [g])

        ############################
        # Conventional rate update #
        # optimised tau

        # update buffer
        shift_first_dimension!(all_lambda_cro_buffer, 1) # move 1 back in time 
        all_lambda_cro_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_cro_buffer[1, 2:end, :] .= all_lambda_cro_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers            
            if step > g.delay_steps
                I_in_cro = J * F[l, :, :]' * all_lambda_cro_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_cro .= 0
            end

            h_cro_current[l, :] = broadcast(update_potential_cr, h_cro_current[l, :], I_in_cro, [tau], all_parameters[l, :], [g])
            @views gain_approx!(cro_current[l, :], h_cro_current[l, :], lerps[l, :]) # must use views!

            all_lambda_cro_current[l+1, :] = G[l, :, :] * cro_current[l, :] / N
        end

        if step > g.delay_steps
            I_out_cro = J * all_lambda_cro_buffer[end, end, :] * sqrt(P) # factoro sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_cro_current = broadcast(update_potential_cr, h_out_cro_current, I_out_cro, [tau], [out_parameters], [g])

        ##########################
        # Update MSE calculation #
        ##########################
        # online update of mean and variance across time
        fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
        fit!.(MSE_total_cr, (h_cr_current .- h_s_current).^2)
        fit!.(MSE_total_cro, (h_cro_current .- h_s_current).^2)

        fit!.(normalisation_consts, h_s_current)

        # idem for out potential
        fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
        fit!.(MSE_total_out_cr, (h_out_cr_current .- h_out_s_current).^2)
        fit!.(MSE_total_out_cro, (h_out_cro_current .- h_out_s_current).^2)

        fit!.(normalisation_consts_out, h_out_s_current)
        
        fit!.(FRgr, r_current)
        fit!.(FRcr, cr_current)
        fit!.(FRcro, cro_current)

        next!(progress) # update progress bar
    end
    finish!(progress)

    normalisation_consts = var.(normalisation_consts) * (g.n_steps/(g.n_steps+1)) # make variance unbiased (important to follow NMSE def!)
    normalisation_consts_out = var.(normalisation_consts_out) * (g.n_steps/(g.n_steps+1))

    MSE_total_r = mean.(MSE_total_r)
    MSE_total_out_r = mean.(MSE_total_out_r)
    MSE_total_cr = mean.(MSE_total_cr)
    MSE_total_out_cr = mean.(MSE_total_out_cr)
    MSE_total_cro = mean.(MSE_total_cro)
    MSE_total_out_cro = mean.(MSE_total_out_cro)
    # NMSE = MSE ./ normalisation_consts (for neuron-wise normalisation)

    FRs = mean.(FRs) ./ g.dt
    FRgr = mean.(FRgr)
    FRcr = mean.(FRcr)
    FRcro = mean.(FRcro)

    # It has been verified that h_s_current is EXACTLY identical to h_s[end, :, :] from original implementation. Idem for out and rate methods
    # The NMSE on the other hand does have tiny differences (O(1e-15)) due to numerical imprecisions of online calculation

    return MSE_total_r, MSE_total_out_r, MSE_total_cr, MSE_total_out_cr, MSE_total_cro, MSE_total_out_cro, FRs, FRgr, FRcr, FRcro, normalisation_consts, normalisation_consts_out
end
#####################
# Q update schedule #
#####################
# Q only contains history. Current time step is contained in rho(t|t_hat) in front.
# buffer_size = k_max - 1
#
# Q = shift(Q)
# Q[1] = r[step-1]
# Q[2] *= exp(-f(eta(1) + h_r[step-1])*g.dt)
# Q[3] *= exp(-f(eta(2) + h_r[step-1])*g.dt)
# ...
# Q[buffer_size] *= exp(-f(eta(buffer_size-1) + h_r[step-1])*g.dt)
######



##################################
# Spiking and HDR and OR and LNC #
##################################

function run_spiking_vs_history_dependent_rate_vs_ordinary_rate_vs_lnc_online(network_params::ff_params{SRM0}; seed=nothing, show_progress::Bool=false, tau::Number=10.0, linearisation_fraction::Number=1.0)
    # runs both the spiking network and the rate network simultaneously without storing trajectories
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    F = network_params.F
    G = network_params.G
    J = network_params.J
    lambda_in = network_params.lambda_in
    all_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    ############################
    # Spike network parameters #

    h_s_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_s_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    all_lambda_s_current = zeros(n_layers+1, P)
    all_lambda_s_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(h_s_current...), vcat(all_parameters...), g), size(h_s_current)) .+ 1 # from individual parameters

    p_spikes = Array{Float64}(undef, N)
    did_spike = Array{Bool}(undef, N)
    I_in_s = zeros(N)
    I_out_s = zeros(P)

    #####################################
    # History-Dependent Rate parameters #
    buffer_size = Int(maximum(getproperty.(all_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt

    h_r_prev = copy(h_s_current) # Float64; (n_layers, N)
    h_r_current = copy(h_s_current)
    h_out_r_current = copy(h_out_s_current)

    r_current = gain(h_r_current, all_parameters, g) # Float64; (n_layers, N)

    all_lambda_r_current = copy(all_lambda_s_current)
    all_lambda_r_buffer = copy(all_lambda_s_buffer) 

    Q = initialise_Q(h_r_current, r_current, buffer_size, all_parameters, g) # shape (buffer_size, n_layers, N)

    eta_array_all = eta(age_array, all_parameters) # same shape as Q
    I_in_r = zeros(N)
    I_out_r = zeros(P)

    
    ############################
    # Ordinary Rate parameters #
    # both naive (OR) and optimised (ORO)
    h_cr_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_cr_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)
    h_cro_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_cro_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    # Linearly interpolate the gain function of every neuron
    lerps = Array{Any}(undef, n_layers, N)
    gain_progress = Progress(N, showspeed=true, dt=max(0.1, N*n_layers*1e-5), desc="Find ϕ's:", enabled=show_progress)
    update!(gain_progress, 0)
    Threads.@threads for i in 1:N
        for layer in 1:n_layers
            gain_i = gain(DEFAULT_H_RANGE, all_parameters[layer, i], g)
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

    cr_current = similar(h_cr_current)
    @views gain_approx!(cr_current, h_cr_current, lerps) # views is necessary to write in place to slice!

    all_lambda_cr_current = zeros(n_layers+1, P)
    all_lambda_cr_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    I_in_cr = zeros(N)
    I_out_cr = zeros(P)

    cro_current = similar(h_cro_current)
    @views gain_approx!(cro_current, h_cro_current, lerps) # views is necessary to write in place to slice!

    all_lambda_cro_current = zeros(n_layers+1, P)
    all_lambda_cro_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    I_in_cro = zeros(N)
    I_out_cro = zeros(P)

    #######################################
    # Linear Nonlinear Cascade parameters #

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
            h_LR = all_parameters[layer, i].u_rest + linearisation_fraction*(all_parameters[layer, i].theta - all_parameters[layer, i].u_rest) 
            all_G_est[:, layer, i] = estimate_linear_response(h_LR, dI, all_parameters[layer, i], g_LR) # NOT reversed!!
        end
        next!(LR_progress)
    end
    finish!(LR_progress)

    h_lin_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N) # used for linear-nonlinear computation
    h_ref_current = getproperty.(all_parameters, :u_rest) # Float64; (n_layers, N) # used only for comparing directly to other methods
    h_out_ln_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)
    ln_current = similar(h_lin_current)
    @views gain_approx!(ln_current, h_lin_current, lerps) # views is necessary to write in place to slice!

    all_lambda_ln_current = zeros(n_layers+1, P)
    all_lambda_ln_buffer = zeros(lr_length + g.delay_steps - 1, n_layers+1, P) # LONGER BUFFER! same convention as Q; index 1 is most recent. Must be initialised as zero!

    I_ref_ln = zeros(N)
    I_out_ln = zeros(P)

    ####################
    # NMSE calculation #

    MSE_total_r = map(copy, fill(KahanMean(), n_layers, N)) # KahanMean is slightly more accurate online calculation of Mean (generally)
    MSE_total_cr = map(copy, fill(KahanMean(), n_layers, N))
    MSE_total_cro = map(copy, fill(KahanMean(), n_layers, N))
    MSE_total_ln = map(copy, fill(KahanMean(), n_layers, N))
    normalisation_consts = map(copy, fill(KahanVariance(), n_layers, N)) # variance includes mean as estimate

    FRs = map(copy, fill(KahanMean(), n_layers, N))
    FRgr = map(copy, fill(KahanMean(), n_layers, N))
    FRcr = map(copy, fill(KahanMean(), n_layers, N))
    FRcro = map(copy, fill(KahanMean(), n_layers, N))
    FRln = map(copy, fill(KahanMean(), n_layers, N))

    # idem for out potential
    MSE_total_out_r = map(copy, fill(KahanMean(), P))
    MSE_total_out_cr = map(copy, fill(KahanMean(), P))
    MSE_total_out_cro = map(copy, fill(KahanMean(), P))
    MSE_total_out_ln = map(copy, fill(KahanMean(), P))
    normalisation_consts_out = map(copy, fill(KahanVariance(), P))

    # initialise for step 1
    fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
    fit!.(MSE_total_cr, (h_cr_current .- h_s_current).^2)
    fit!.(MSE_total_cro, (h_cro_current .- h_s_current).^2)
    fit!.(MSE_total_ln, (h_ref_current .- h_s_current).^2)

    fit!.(normalisation_consts, h_s_current)
    # no fit for FRs as this is not initialised at step 1

    # idem for out potential
    fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
    fit!.(MSE_total_out_cr, (h_out_cr_current .- h_out_s_current).^2)
    fit!.(MSE_total_out_cro, (h_out_cro_current .- h_out_s_current).^2)
    fit!.(MSE_total_out_ln, (h_out_ln_current .- h_out_s_current).^2)

    fit!.(normalisation_consts_out, h_out_s_current)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc="All networks:", enabled=show_progress)
    for step in 2:g.n_steps+1
        ##########################
        # Spiking network update #

        # update buffer
        shift_first_dimension!(all_lambda_s_buffer, 1) # move 1 back in time 
        all_lambda_s_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_s_buffer[1, 2:end, :] .= all_lambda_s_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers            
            if step > g.delay_steps
                I_in_s = J * F[l, :, :]' * all_lambda_s_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_s .= 0
            end

            h_s_current[l, :] = broadcast(update_potential, h_s_current[l, :], I_in_s, all_parameters[l, :], [g])
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, all_parameters[l, :]) .+ h_s_current[l, :], all_parameters[l, :])*g.dt)

            did_spike .= rand(N) .< p_spikes
            last_spikes_step[l, did_spike] .= step

            all_lambda_s_current[l+1, :] = G[l, :, :] * did_spike / g.dt / N
            
            # spiking FR is fit per layer as `did_spike` is a shared temporary array
            fit!.(view(FRs, l, :), did_spike)
        end

        if step > g.delay_steps
            I_out_s = J * all_lambda_s_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_s_current = broadcast(update_potential, h_out_s_current, I_out_s, [out_parameters], [g])

        ##########################
        # HD Rate network update #
        
        # update buffers
        shift_first_dimension!(all_lambda_r_buffer, 1) # move 1 back in time 
        all_lambda_r_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_r_buffer[1, 2:end, :] .= all_lambda_r_current[2:end, :] # all other layers

        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        Q[1, :, :] = copy(r_current) # k=0 gives activity itself, no dt! (called r_current but is actually r of previous step)

        # update neurons
        for l in 1:n_layers
            if step > g.delay_steps
                I_in_r = J * F[l, :, :]' * all_lambda_r_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_r .= 0
            end

            # Step 1: Update potential
            h_r_current[l, :] = broadcast(update_potential, h_r_current[l, :], I_in_r, all_parameters[l, :], [g])
            
            # Step 2: Update Q
            exps_inst = exp.(-f(h_r_current[l, :], all_parameters[l, :])*g.dt)
            Threads.@threads for i in 1:N
                rhos_history = f(h_r_prev[l, i] .+ eta_array_all[1:end-1, l, i], all_parameters[l, i])
                exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Step 3: Calculate new activity
                rhos_now = f(h_r_current[l, i] .+ eta_array_all[:, l, i], all_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r_current[l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end

            all_lambda_r_current[l+1, :] = G[l, :, :] * r_current[l, :] / N
        end
        h_r_prev = copy(h_r_current)

        if step > g.delay_steps
            I_out_r = J * all_lambda_r_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r_current = broadcast(update_potential, h_out_r_current, I_out_r, [out_parameters], [g])

        ############################
        # Conventional rate update #
        # naive

        # update buffer
        shift_first_dimension!(all_lambda_cr_buffer, 1) # move 1 back in time 
        all_lambda_cr_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_cr_buffer[1, 2:end, :] .= all_lambda_cr_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers
            if step > g.delay_steps
                I_in_cr = J * F[l, :, :]' * all_lambda_cr_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_cr .= 0
            end

            h_cr_current[l, :] = broadcast(update_potential, h_cr_current[l, :], I_in_cr, all_parameters[l, :], [g])
            @views gain_approx!(cr_current[l, :], h_cr_current[l, :], lerps[l, :]) # must use views!

            all_lambda_cr_current[l+1, :] = G[l, :, :] * cr_current[l, :] / N
        end

        if step > g.delay_steps
            I_out_cr = J * all_lambda_cr_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_cr_current = broadcast(update_potential, h_out_cr_current, I_out_cr, [out_parameters], [g])

        ############################
        # Conventional rate update #
        # optimised tau

        # update buffer
        shift_first_dimension!(all_lambda_cro_buffer, 1) # move 1 back in time 
        all_lambda_cro_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_cro_buffer[1, 2:end, :] .= all_lambda_cro_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers            
            if step > g.delay_steps
                I_in_cro = J * F[l, :, :]' * all_lambda_cro_buffer[end, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_in_cro .= 0
            end

            h_cro_current[l, :] = broadcast(update_potential_cr, h_cro_current[l, :], I_in_cro, [tau], all_parameters[l, :], [g])
            @views gain_approx!(cro_current[l, :], h_cro_current[l, :], lerps[l, :]) # must use views!

            all_lambda_cro_current[l+1, :] = G[l, :, :] * cro_current[l, :] / N
        end

        if step > g.delay_steps
            I_out_cro = J * all_lambda_cro_buffer[end, end, :] * sqrt(P) # factoro sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_cro_current = broadcast(update_potential_cr, h_out_cro_current, I_out_cro, [tau], [out_parameters], [g])

        #####################
        # LN Cascade update #
        
        # update buffer
        shift_first_dimension!(all_lambda_ln_buffer, 1) # move 1 back in time 
        all_lambda_ln_buffer[1, 1, :] .= lambda_in[step-1, :] / J # = λ_0/J = external input
        all_lambda_ln_buffer[1, 2:end, :] .= all_lambda_ln_current[2:end, :] # all other layers

        # update neurons
        for l in 1:n_layers
            I_hist = J * all_lambda_ln_buffer[g.delay_steps:end, l, :] * F[l, :, :] # shape (lr_length, N) with [step-1:end]=0 (initialisation!)
                       
            if step > g.delay_steps
                I_ref_ln = J * F[l, :, :]' * all_lambda_ln_buffer[g.delay_steps, l, :] # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
            else
                I_ref_ln .= 0
            end

            for i in 1:N
                h_lin_current[l, i] = all_parameters[l, i].u_rest + sum(I_hist[:, i] .* all_G_est[:, l, i]) # WITH resting potential! full G can be used (not reversed) when buffer is padded with zeros
                ln_current[l, i] = lerps[l, i](h_lin_current[l, i]) # lerps is shared with conventional rate; should include rest
            end

            h_ref_current[l, :] = broadcast(update_potential, h_ref_current[l, :], I_ref_ln, all_parameters[l, :], [g])
            all_lambda_ln_current[l+1, :] = G[l, :, :] * ln_current[l, :] / N
        end

        if step > g.delay_steps
            I_out_ln = J * all_lambda_ln_buffer[g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_ln_current = broadcast(update_potential, h_out_ln_current, I_out_ln, [out_parameters], [g])

        ##########################
        # Update MSE calculation #
        ##########################
        # online update of mean and variance across time
        fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
        fit!.(MSE_total_cr, (h_cr_current .- h_s_current).^2)
        fit!.(MSE_total_cro, (h_cro_current .- h_s_current).^2)
        fit!.(MSE_total_ln, (h_ref_current .- h_s_current).^2)

        fit!.(normalisation_consts, h_s_current)

        # idem for out potential
        fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
        fit!.(MSE_total_out_cr, (h_out_cr_current .- h_out_s_current).^2)
        fit!.(MSE_total_out_cro, (h_out_cro_current .- h_out_s_current).^2)
        fit!.(MSE_total_out_ln, (h_out_ln_current .- h_out_s_current).^2)

        fit!.(normalisation_consts_out, h_out_s_current)
        
        fit!.(FRgr, r_current)
        fit!.(FRcr, cr_current)
        fit!.(FRcro, cro_current)
        fit!.(FRln, ln_current)
        
        next!(progress) # update progress bar
    end
    finish!(progress)
    
    normalisation_consts = var.(normalisation_consts) * (g.n_steps/(g.n_steps+1)) # make variance unbiased (important to follow NMSE def!)
    normalisation_consts_out = var.(normalisation_consts_out) * (g.n_steps/(g.n_steps+1))

    MSE_total_r = mean.(MSE_total_r)
    MSE_total_out_r = mean.(MSE_total_out_r)
    MSE_total_cr = mean.(MSE_total_cr)
    MSE_total_out_cr = mean.(MSE_total_out_cr)
    MSE_total_cro = mean.(MSE_total_cro)
    MSE_total_out_cro = mean.(MSE_total_out_cro)
    MSE_total_ln = mean.(MSE_total_ln)
    MSE_total_out_ln = mean.(MSE_total_out_ln)
    # NMSE = MSE ./ normalisation_consts (for neuron-wise normalisation)

    FRs = mean.(FRs) ./ g.dt
    FRgr = mean.(FRgr)
    FRcr = mean.(FRcr)
    FRcro = mean.(FRcro)
    FRln = mean.(FRln)

    # It has been verified that h_s_current is EXACTLY identical to h_s[end, :, :] from original implementation. Idem for out and rate methods
    # The NMSE on the other hand does have tiny differences (O(1e-15)) due to numerical imprecisions of online calculation

    return MSE_total_r, MSE_total_out_r, MSE_total_cr, MSE_total_out_cr, MSE_total_cro, MSE_total_out_cro, MSE_total_ln, MSE_total_out_ln, FRs, FRgr, FRcr, FRcro, FRln, normalisation_consts, normalisation_consts_out
end
#####################
# Q update schedule #
#####################
# Q only contains history. Current time step is contained in rho(t|t_hat) in front.
# buffer_size = k_max - 1
#
# Q = shift(Q)
# Q[1] = r[step-1]
# Q[2] *= exp(-f(eta(1) + h_r[step-1])*g.dt)
# Q[3] *= exp(-f(eta(2) + h_r[step-1])*g.dt)
# ...
# Q[buffer_size] *= exp(-f(eta(buffer_size-1) + h_r[step-1])*g.dt)
######