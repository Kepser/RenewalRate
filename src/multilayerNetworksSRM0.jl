# Relies on FunctionsSRM0.jl

######################
# Network parameters #
######################

struct ff_params_SRM0
    F::Array{Float64} # incoming weights, n_layers x P x N
    G::Array{Float64} # outgoing weights, n_layers x P x N
    J::Float64 # weight scaling
    lambda_in::Array{Float64} # n_steps+1 x P
    
    hidden_parameters::Array{SRM0_parameters} # n_layers x N
    out_parameters::AbstractParameters
    g::global_parameters

    # inferred parameters
    N::Int # number of neurons per layer (N_out = P)
    P::Int # number of patterns
    n_layers::Int # number of hidden layers
    

    # Array assertions and size inference
    function ff_params_SRM0(F, G, J, lambda_in, hidden_parameters, out_parameters, g)
        size(F) == size(G) || throw(ArgumentError("F and G must have the same size!"))
        ndims(F) == 3 || throw(ArgumentError("F and G must be 3D arrays of size (n_layers, P, N)!"))
        n_layers, P, N = size(F)

        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must have size (n_layers, N)!"))
        (size(lambda_in) == (g.n_steps+1, P)) || throw(ArgumentError("lambda_in must have size (n_steps+1, P)!"))

        return new(F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers)
    end
end

function generate_ff_params_SRM0(N::Int, P::Int, n_layers::Int, lambda_in::AbstractArray; homogeneous_parameters=nothing, hidden_parameters=nothing, α::Number=1, J::Number=1, g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, seed=nothing)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    
    out_parameters = SRM0_parameters(u_rest=0.0)
    if isnothing(hidden_parameters)
        if !isnothing(homogeneous_parameters)
            isa(homogeneous_parameters, SRM0_parameters) || throw(ArgumentError("homogeneous_parameters must be of type SRM0_parameters!"))
            hidden_parameters = fill(homogeneous_parameters, (n_layers, N))
        else
            hidden_parameters = Array{SRM0_parameters}(undef, n_layers, N)

            # Define distributions to sample parameters from
            abs_dist = Truncated(Normal(5, 1), 3, 10)
            u_rest_dist = Truncated(Normal(10, 3), 0, 15)
            delta_dist = Truncated(Normal(4, 0.75), 0.75, 5)
            theta_dist = Truncated(Normal(22, 1), 20, 30)
            rho_0_dist = Truncated(Normal(1, 0.25), 0.5, 1.5)

            for l in 1:n_layers
                for i in 1:N
                    hidden_parameters[l, i] = SRM0_parameters(abs = rand(abs_dist), u_rest = rand(u_rest_dist), delta = rand(delta_dist),
                                                            theta = rand(theta_dist), rho_0 = rand(rho_0_dist), tau_eta = 20.0, s_max = 80.0)
                end
            end
        end
    else
        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must be of size (n_layers, N)!"))
        isa(hidden_parameters[1], SRM0_parameters) || throw(ArgumentError("hidden_parameters must have entries of type SRM0_parameters!"))
    end

    F, G = generate_connectivity(P, hidden_parameters, α=α, g=g, seed=seed)
    lambda_in_scaled = α * copy(lambda_in)

    return ff_params_SRM0(F, G, J, lambda_in_scaled, hidden_parameters, out_parameters, g)
end


###################
# Spiking network #
###################

function run_spiking(network_params::ff_params_SRM0; seed=nothing, show_progress::Bool=false)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    h = Array{Float64}(undef, g.n_steps+1, n_layers, N) # Input potential of all hidden neurons
    h[1, :, :] = getproperty.(hidden_parameters, :u_rest)

    h_out = Array{Float64}(undef, g.n_steps+1, P) # Input potential of all output neurons
    h_out[1, :] .= out_parameters.u_rest

    all_lambda = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda[:, 1, :] = lambda_in ./ J # = λ_0/J

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(h[1, :, :]...), vcat(hidden_parameters...), g), size(h[1, :, :])) .+ 1 # from individual parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    for l in 1:n_layers; all_lambda[1, l+1, :] = G[l, :, :] * did_spike[1, l, :] / g.dt / N; end # Initialise first time step activity into lambda

    # Helper arrays
    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled = show_progress)
    @inbounds for step in 2:g.n_steps+1
        for l in 1:n_layers

            if step > g.delay_steps
                mul!(I_in, transpose(view(F, l, :, :)), view(all_lambda, step-g.delay_steps, l, :)) # λ_1 is input layer
                I_in .*= J
            else
                I_in .= 0
            end

            @views broadcast!(update_potential, h[step, l, :], h[step-1, l, :], I_in, hidden_parameters[l, :], g)
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, hidden_parameters[l, :]) .+ h[step, l, :], hidden_parameters[l, :])*g.dt)

            did_spike[step, l, :] = rand(N) .< p_spikes
            last_spikes_step[l, did_spike[step, l, :]] .= step

            @views mul!(all_lambda[step, l+1, :], G[l, :, :], did_spike[step, l, :])
            all_lambda[step, l+1, :] ./= (N*g.dt)
            # all_lambda[step, l+1, :] = G[l, :, :] * did_spike[step, l, :] / g.dt / N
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


##########################
# History-Dependent Rate #
##########################

# NOTE: right now this takes twice as long as old implementation as rho is calculated both
# using h[step] as well as h[step-1]. This may be able to be optimised?
function run_history_dependent_rate(network_params::ff_params_SRM0; show_progress::Bool=false)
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
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l, :, :] * r[1, l, :] / N; end # Initialise first time step activity into lambda

    eta_array_all = eta(age_array, hidden_parameters) # same shape as Q
    # exp_eta_all = exp.(eta_array_all ./ permutedims(stack([getproperty.(hidden_parameters, :delta)]), (3, 1, 2))) # same shape as Q
    # NOTE: This optimisation may only be done when f is pure exponential, without limit
    # With limit (which is better for numerical reasons) the product cannot be easily split anymore

    I_in = zeros(N)
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc="Hist.Dep:", enabled = show_progress)
    for step in 2:g.n_steps+1
        # Shift buffer
        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        copy!(view(Q, 1, :, :), view(r, step-1, :, :)) # k=0 gives activity itself, no dt!

        for l in 1:n_layers
            if step > g.delay_steps
                mul!(I_in, transpose(view(F, l, :, :)), view(all_lambda_r, step-g.delay_steps, l, :)) # λ_1 is input layer
                I_in .*= J
            else
                I_in .= 0
            end

            # Update potential
            @views broadcast!(update_potential, h_r[step, l, :], h_r[step-1, l, :], I_in, hidden_parameters[l, :], g)
            
            exps_inst = exp.(-f(h_r[step, l, :], hidden_parameters[l, :])*g.dt)
            Threads.@threads for i in 1:N
                # Update buffer
                rhos_history = f(h_r[step-1, l, i] .+ eta_array_all[1:end-1, l, i], hidden_parameters[l, i])
                exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Calculate new activity
                rhos_now = f(h_r[step, l, i] .+ eta_array_all[:, l, i], hidden_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r[step, l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end

            @views mul!(all_lambda_r[step, l+1, :], G[l, :, :], r[step, l, :])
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



#################
# Ordinary Rate #
#################

function run_ordinary_rate(network_params::ff_params_SRM0; show_progress::Bool=false, tau::Number=10.0)
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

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
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l, :, :] * rate[1, l, :] / N; end # Initialise first time step activity into lambda

    I = zeros(N)
    I_out = zeros(P)

    # Run network #
    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc=" OrdRate:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            
            if step > g.delay_steps
                I = J * F[l, :, :]' * all_lambda_r[step-g.delay_steps, l, :] # λ_1 is input layer
            else
                I .= 0
            end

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

function run_ordinary_rate_cascade(network_params::ff_params_SRM0; show_progress::Bool=false, tau::Number=10.0, kernel_duration::Float64=100.0)
    # Run ordinary rate network using linear kernels instead of differential eqs. for input potential 

    # Generate global kernel
    k_length = round(Int, kernel_duration / network_params.g.dt)
    k_length = min(network_params.g.n_steps+1, k_length)
    timepoints = network_params.g.dt*range(0, k_length-1)

    global_kernel = exp_base(timepoints, tau)
    global_kernel ./= sum(global_kernel) # ensure normalised
    reverse!(global_kernel) # reverse such that kernel[end] = κ(0)

    # Run cascade rate model with generated global kernel
    return run_cascade_rate(network_params, global_kernel, show_progress=show_progress)
end

##################
# Kernel fitting #
##################

function fit_linear_kernels(I_in::AbstractArray, h_target::AbstractArray, g::global_parameters; show_progress::Bool=false, is_global::Bool=true,
                            kernel_duration::Float64=100.0, batch_size::Int=4000)
    # Fit kernels based on input to the neuron and target input potential.
    # is_global=true fits a single, shared kernel for all neurons.
    ndims(I_in) == 3 || throw(ArgumentError("I_in must be 3D (n_steps, n_layers, N). Got ndims=$(ndims(I_in))."))
    size(h_target) == size(I_in) || throw(ArgumentError("h_target must have same shape as I_in."))

    _, n_layers, N = size(I_in)
    
    #####################
    ### Fit kernel(s) ###
    #####################
    k_length = round(Int, kernel_duration / g.dt)
    k_ts = collect(0:k_length-1)*g.dt
    taus = range(2, stop=20, length=10)
    N_base = length(taus) # number of exponentials used for fitting
    N_tot = N * n_layers

    tau_kernels = zeros(Float64, length(taus), k_length)
    for (i, tau) in enumerate(taus)
        tau_kernels[i, :] = exp_base(k_ts, tau)
    end
    
    # compose X and y for least squares
    X_train, y_train = compose_Xy4ls(I_in, h_target, tau_kernels) # X: (T, N_base, N_tot), y: (T, N_tot)

    if is_global
        # Reshape training data to fit a single global kernel
        train_length = size(X_train, 1)
        X_train = reshape(permutedims(X_train, (1, 3, 2)), N_tot*train_length, N_base, 1) # [train_length, N_base, N_tot] to [N_tot*train_length, N_base, 1]
        y_train = reshape(y_train, N_tot*train_length, 1) # [T, N_tot] to [N_tot*T, 1]

        # fit all at once
        betas = constrained_ls(X_train, y_train; log = false)

        # compose kernels
        global_kernel = zeros(k_length)
        for i_tau in 1:N_base
            global_kernel .+= betas[i_tau, 1] * tau_kernels[i_tau,:]
        end 
        global_kernel ./= sum(global_kernel) # Normalise

        # Reverse order such that kernel[end] = κ(0)
        reverse!(global_kernel, dims=1)
        return global_kernel
    else
        # fit betas
        betas = zeros(eltype(X_train), N_base, N_tot)
        @showprogress 1 "Fitting batches..." enabled=show_progress for ni in 1:batch_size:N_tot
            ni_end = min(ni + batch_size - 1, N_tot)
            betas[:, ni:ni_end] .= constrained_ls(
                X_train[:, :, ni:ni_end],
                y_train[:, ni:ni_end];
                log = false
            )
        end
        betas = reshape(betas, N_base, n_layers, N)

        # compose kernels
        all_kernels = zeros(k_length, n_layers, N)
        for layer in 1:n_layers
            for i_N in 1:N
                kernel = view(all_kernels, :, layer, i_N)
                for i_tau in 1:N_base
                    kernel .+= betas[i_tau, layer, i_N] * tau_kernels[i_tau,:]
                end 
                kernel ./= sum(kernel) # Normalise
            end
        end

        # Reverse order such that kernel[end] = κ(0)
        reverse!(all_kernels, dims=1)
        return all_kernels
    end
end

function fit_and_run_optimized_rate(network_params::ff_params_SRM0; show_progress::Bool=false, seed_train::Union{Int,String}="train",
                                    T_train::Float64=5000.0, fitkwargs...)
    # Fit the kernels of a linear-nonlinear cascade model by setting the target rate to that generated by HDR.
    # Using the inverse of the gain function to define a target input potential makes this a linear problem.
    # fitkwargs: is_global::Bool=true, kernel_duration::Float64=100.0, batch_size::Int=4000

    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    #################################################################
    ### Construct the training set                                ###
    ###     Get I_in_all (X) and h_target (y) for fitting kernels ###
    #################################################################
    g_train = global_parameters(
        dt = g.dt,      # ms
        T = T_train,    # ms
        delay = g.delay # ms
    )
    external_input_train = generate_gaussian_input(P, g_train, seed=seed_train)
    lambda_in_train = 30 * external_input_train # multiply by α explicitly. α=30 for Gaussian input
    network_params_train = ff_params_SRM0(F, G, J, lambda_in_train, hidden_parameters, out_parameters, g_train) 
    ## simulate the history_dependent rate model to get all_lambda_hdr and rate_hdr
    _, _, rate_hdr, all_lambda_hdr = run_history_dependent_rate(network_params_train, show_progress=show_progress)
    ## Calculate I_in_all (X) and h_target (y)
    I_in_all = zeros(g_train.n_steps+1, n_layers, N)
    for l in 1:n_layers
        I_in_all[1+g_train.delay_steps:end, l, :] = network_params_train.J * all_lambda_hdr[1:g_train.n_steps+1-g_train.delay_steps, l, :] * network_params_train.F[l, :, :] # λ_1 is input layer
    end 
    h_target = calculate_target_potential(I_in_all, rate_hdr, DEFAULT_H_RANGE, network_params_train.hidden_parameters, g_train, show_progress=show_progress)

    # Fit the kernel(s) to the target potentials
    linear_kernels = fit_linear_kernels(I_in_all, h_target, g; show_progress=show_progress, fitkwargs...)
    
    # Run cascade rate model with generated kernel(s)
    return run_cascade_rate(network_params, linear_kernels, show_progress=show_progress)
end

############################
# Linear Nonlinear Cascade #
############################

function run_cascade_rate(network_params::ff_params_SRM0; show_progress::Bool=false, linearisation_fraction::Number=1.0, kernel_duration::Float64=100.0)
    # Cascade model where the kernel is based on the linear response of neurons.
    # The neuron-specific linearisation point is set as h0 = u_rest + linearisation_fraction*(theta - u_rest)

    N = network_params.N
    n_layers = network_params.n_layers
    hidden_parameters = network_params.hidden_parameters
    g = network_params.g

    # Numerically find the linear response of every neuron
    k_length = round(Int, kernel_duration / g.dt)
    k_length = min(g.n_steps+1, k_length)
    g_LR = global_parameters(
        dt = g.dt,   # ms
        T = g.dt*(k_length-1), # ms
        delay = g.delay-g.dt # ms
    )
    dI = 0.1 # mV

    all_G_est = Array{Float64}(undef, k_length, n_layers, N)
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
    # No need to reverse the kernel

    # Run cascade rate model with generated neuron-specific kernels
    return run_cascade_rate(network_params, all_G_est, show_progress=show_progress)
end

function run_cascade_rate(network_params::ff_params_SRM0, linear_kernels::AbstractArray; show_progress::Bool=false)
    # Cascade model based on predefined kernels

    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    ndims(linear_kernels) ∈ [1, 3] || throw(ArgumentError("linear_kernels must be either 1D (global) or 3D (per-neuron)!"))
    is_global = ndims(linear_kernels) == 1

    is_global || (size(linear_kernels, 2) == n_layers && size(linear_kernels, 3) == N) || throw(ArgumentError("Per-neuron linear_kernels must be of shape (k_length, n_layers, N)! Got $(size(linear_kernels)), expected (_, $n_layers, $N)."))
    k_length = size(linear_kernels, 1)

    # Detect if kernels are oriented correctly; they should be reversed with respect to time
    k_half = ceil(Int, k_length/2)
    checked_kernel = (is_global ? linear_kernels : linear_kernels[:, 1, 1])
    if sum(abs.(checked_kernel[1:k_half])) > sum(abs.(checked_kernel[min(k_half+1, k_length):end]))
        @warn "Detected non-reversed kernels! Reversing..."

        reverse!(linear_kernels, dims=1)
    end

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

    ###############
    # Run network #
    ###############
    
    h_k = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_k[1, :, :] .= 0 # u_rest is handled elsewhere

    rate = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    @views gain_approx!(rate[1, :, :], h_k[1, :, :], lerps) # views is necessary to write in place to slice!

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    all_lambda_r = zeros(g.n_steps+1, n_layers+1, P)
    all_lambda_r[:, 1, :] = lambda_in ./ J # = λ_0/J
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l, :, :] * rate[1, l, :] / N; end # Initialise first time step activity into lambda
    
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc=" Cascade:", enabled = show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_hist = J * all_lambda_r[max(1, step-g.delay_steps+1-k_length):step-g.delay_steps, l, :] * F[l, :, :] # shape (step-g.delay_steps, N) up to (k_length, N)
            Threads.@threads for i in 1:N
                if is_global
                    h_k[step, l, i] = sum(I_hist[:, i] .* linear_kernels[max(1, k_length-step+g.delay_steps+1):end]) # without resting potential!
                else
                    h_k[step, l, i] = sum(I_hist[:, i] .* linear_kernels[max(1, k_length-step+g.delay_steps+1):end, l, i]) # without resting potential!
                end
                rate[step, l, i] = lerps[l, i](h_k[step, l, i]) # h is relative to resting potential implicitly!
            end
            all_lambda_r[step, l+1, :] = G[l, :, :] * rate[step, l, :] / N
        end

        if step > g.delay_steps
            I_out = J * all_lambda_r[step-g.delay_steps, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r[step, :] = broadcast(update_potential, h_out_r[step-1, :], I_out, [out_parameters], [g])

        next!(progress) # update progress bar
    end
    finish!(progress)

    # Reconstruct input potentials based on lambda's for meaningful comparison with other models
    # h_recon = zeros(size(h_k)...)
    h_recon = similar(h_k)
    tau = hidden_parameters[1].tau_mem
    for layer in 1:n_layers
        u_rest_array = getproperty.(hidden_parameters[layer, :], :u_rest)
        h_recon[g.delay_steps:end, layer, :] = J * lambda_to_kappa(all_lambda_r[1:end-g.delay_steps+1, layer, :], tau, g) * F[layer, :, :]
        h_recon[:, layer, :] .+= reshape(u_rest_array, (1, N))
    end

    return h_recon, h_out_r, rate, all_lambda_r
end