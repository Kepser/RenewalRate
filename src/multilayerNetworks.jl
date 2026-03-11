# Relies on functionsSRM0.jl

######################
# Network parameters #
######################

struct ff_params{T<:AbstractParameters}
    F::Vector{Array{Float64, 2}} # incoming weights, (n_layers, (N x P))
    G::Vector{Array{Float64, 2}} # outgoing weights, (n_layers, (P x N))
    J::Float64 # weight scaling
    lambda_in::Array{Float64, 2} # n_steps+1 x P
    
    hidden_parameters::Array{T, 2} # n_layers x N
    out_parameters::T
    g::global_parameters

    # inferred parameters
    N::Int # number of neurons per layer (N_out = P)
    P::Int # number of patterns
    n_layers::Int # number of hidden layers

    # Array assertions and size inference
    function ff_params{T}(F::AbstractVector{<:AbstractArray{<:Number, 2}}, G::AbstractVector{<:AbstractArray{<:Number, 2}}, J::Number, lambda_in::AbstractArray{<:Number, 2},
                          hidden_parameters::AbstractArray{T, 2}, out_parameters::T, g::global_parameters) where T<:AbstractParameters
        !isempty(F) || throw(ArgumentError("F cannot be empty!"))
        size(F) == size(G) || throw(ArgumentError("F and G must have the same number of layers!"))
        all(size.(transpose.(F)) .== size.(G)) || throw(ArgumentError("F and G must have the same size (one transposed)!"))
        all(A -> size(A) == size(F[1]), F) || throw(ArgumentError("F must have same shape for each layer!"))
        n_layers = length(F)
        N, P = size(F[1])

        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must have size (n_layers, N)!"))
        size(lambda_in) == (g.n_steps+1, P) || throw(ArgumentError("lambda_in must have size (n_steps+1, P)!"))

        return new(F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers)
    end
end

function generate_parameters(::Type{SRM0}, dims::Dims, g::global_parameters; seed::Union{Nothing, Integer, AbstractString}=nothing, kwargs...)
    # Define distributions to sample parameters from (if not specified in kwargs)
    abs_dist = Truncated(Normal(5, 1), 3, 10)
    u_rest_dist = Truncated(Normal(10, 3), 0, 15)
    delta_dist = Truncated(Normal(4, 0.75), 0.75, 5)
    theta_dist = Truncated(Normal(22, 1), 20, 30)
    rho_0_dist = Truncated(Normal(1, 0.25), 0.5, 1.5)

    # Set seed if specified
    !isnothing(seed) && Random.seed!(seed)

    # Create array and sample for each element
    params = Array{SRM0_parameters}(undef, dims)
    for I in CartesianIndices(params)
        params[I] = SRM0_parameters(
            abs     = get(kwargs, :abs, rand(abs_dist)),
            u_rest  = get(kwargs, :u_rest, rand(u_rest_dist)),
            delta   = get(kwargs, :delta, rand(delta_dist)),
            theta   = get(kwargs, :theta, rand(theta_dist)),
            rho_0   = get(kwargs, :rho_0, rand(rho_0_dist)),
            tau_eta = get(kwargs, :tau_eta, 20.0),
            eta_0   = get(kwargs, :eta_0, 20.0),
            s_max   = get(kwargs, :s_max, 80.0)
        )
    end
    return params
end
function generate_parameters(T::Type{<:AbstractLIF}, dims::Dims, g::global_parameters; seed::Union{Nothing, Integer, AbstractString}=nothing, kwargs...)
    # Define distributions to sample parameters from (if not specified in kwargs)
    abs_dist = Truncated(Normal(5, 1), 3, 10)
    u_rest_dist = Truncated(Normal(7, 3), 0, 15)
    u_reset_dist = Truncated(Normal(-2, 3), -10, 0)
    delta_dist = Truncated(Normal(4, 0.75), 0.75, 5)
    theta_dist = Truncated(Normal(22, 1), 20, 30)
    rho_0_dist = Truncated(Normal(1, 0.25), 0.5, 1.5)

    # Set seed if specified
    !isnothing(seed) && Random.seed!(seed)

    # Create array and sample for each element
    params = Array{T}(undef, dims)
    if T === LIF_parameters_discrete
        for I in CartesianIndices(params)
            params[I] = LIF_parameters_discrete(
                k_abs   = get(kwargs, :k_abs, round(Int, rand(abs_dist) / g.dt)),
                u_rest  = get(kwargs, :u_rest, rand(u_rest_dist)),
                u_reset = get(kwargs, :u_reset, rand(u_reset_dist)),
                delta   = get(kwargs, :delta, rand(delta_dist)),
                theta   = get(kwargs, :theta, rand(theta_dist)),
                rho_0   = get(kwargs, :rho_0, rand(rho_0_dist)),
                k_max   = get(kwargs, :k_max, round(Int, 40.0 / g.dt)),
                g=g
            )
        end
    else
        for I in CartesianIndices(params)            
            params[I] = LIF_parameters(
                abs     = get(kwargs, :abs, rand(abs_dist)),
                u_rest  = get(kwargs, :u_rest, rand(u_rest_dist)),
                u_reset = get(kwargs, :u_reset, rand(u_reset_dist)),
                delta   = get(kwargs, :delta, rand(delta_dist)),
                theta   = get(kwargs, :theta, rand(theta_dist)),
                rho_0   = get(kwargs, :rho_0, rand(rho_0_dist)),
                s_max   = get(kwargs, :s_max, 40.0)
            )
        end
    end
    return params
end

"""
Generate parameters for a feedforward network, including neuron-specific parameters and connectivity.
The first argument specifies the type of network, and should be one of [SRM0, LIF, LIF_discrete]
(aliases for [SRM0_parameters, LIF_parameters, LIF_parameters_discrete]).

If `homogeneous_parameters` or `hidden_parameters` is specified, these are used instead of generating
new parameters, where the latter takes priority in case both are supplied.
"""
function generate_ff_params(::Type{T}, N::Int, P::Int, n_layers::Int, lambda_in::AbstractArray;
                            homogeneous_parameters::Union{Nothing, T}=nothing,
                            hidden_parameters::Union{Nothing, T}=nothing,
                            α::Number=1,
                            J::Number=1,
                            g::global_parameters=DEFAULT_GLOBAL_PARAMETERS,
                            seed::Union{Nothing, Integer, AbstractString}=nothing) where {T<:AbstractParameters}
    
    # Parameters
    out_parameters = T(u_rest=0.0)
    if isnothing(hidden_parameters)
        if isnothing(homogeneous_parameters)
            hidden_parameters = generate_parameters(T, (n_layers, N), g, seed=seed)
        else
            hidden_parameters = fill(homogeneous_parameters, (n_layers, N))
        end
    else
        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must be of size (n_layers, N)!"))
    end

    # Connectivity
    F, G = generate_connectivity(P, hidden_parameters, α=α, g=g, seed=seed)
    lambda_in_scaled = α * copy(lambda_in)

    return ff_params{T}(F, G, J, lambda_in_scaled, hidden_parameters, out_parameters, g)
end

# Default (α, J) configurations
const DEFAULT_MULTISTEP     = (α=14, J=1.0)
const DEFAULT_GAUSSIAN_SRM0 = (α=30, J=1.4, linearisation_fraction=1.4)
const DEFAULT_GAUSSIAN_LIF  = (α=30, J=0.71, linearisation_fraction=0.3)


#################
# Ordinary Rate #
#################

function run_ordinary_rate(network_params::ff_params{<:AbstractParameters}; show_progress::Bool=false, tau::Number=10.0)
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
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l] * rate[1, l, :] / N; end # Initialise first time step activity into lambda

    I = zeros(N)
    I_out = zeros(P)

    # Run network #
    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc=" OrdRate:", enabled=show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            
            if step > g.delay_steps
                I = J * F[l] * all_lambda_r[step-g.delay_steps, l, :] # λ_1 is input layer
            else
                I .= 0
            end

            h_free_r[step, l, :] = broadcast(update_potential, h_free_r[step-1, l, :], I, [tau], hidden_parameters[l, :], [g])
            @views gain_approx!(rate[step, l, :], h_free_r[step, l, :], lerps[l, :]) # must use views
            all_lambda_r[step, l+1, :] = G[l] * rate[step, l, :] / N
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

function run_ordinary_rate_cascade(network_params::ff_params{<:AbstractParameters}; show_progress::Bool=false, tau::Number=10.0, kernel_duration::Float64=100.0)
    # Run ordinary rate network using NON-NORMALISED linear kernels instead of differential eqs. for input potential 

    # Generate global kernel
    k_length = round(Int, kernel_duration / network_params.g.dt)
    k_length = min(network_params.g.n_steps+1, k_length)
    timepoints = network_params.g.dt*range(0, k_length-1)

    global_kernel = exp_base(timepoints, tau, normalise=false) ./ tau # NOTE: NOT NORMALISED!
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
    X_train, y_train = compose_Xy4ls(I_in, h_target, tau_kernels; show_progress) # X: (T, N_base, N_tot), y: (T, N_tot)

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
        progress = Progress(N_tot, showspeed=true, dt=1, desc="BatchFit:", enabled=show_progress)
        for ni in 1:batch_size:N_tot
            ni_end = min(ni + batch_size - 1, N_tot)
            betas[:, ni:ni_end] .= constrained_ls(
                X_train[:, :, ni:ni_end],
                y_train[:, ni:ni_end];
                log = false
            )
            update!(progress, ni_end) # update explicitly with the number of neurons already covered
        end
        finish!(progress)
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

"""
Fit the kernels of a linear-nonlinear cascade model by setting the target rate to that generated by HDR.
Using the inverse of the gain function to define a target input potential makes this a linear problem.

fitkwargs: is_global::Bool=true, kernel_duration::Float64=100.0, batch_size::Int=4000

ff_params may be supplied to define the training setup. If not supplied, `seed_train` and `T_train` are
used to generate training data with gaussian external input.
"""
function fit_optimized_rate(network_params_train::Union{ff_params{T}, Nothing}; show_progress::Bool=false,
                            fitkwargs...) where T<:AbstractParameters
    g_train = network_params_train.g

    ## simulate the history_dependent rate model to get all_lambda_hdr and rate_hdr
    n_layers = network_params_train.n_layers
    N = network_params_train.N
    _, _, rate_hdr, all_lambda_hdr = run_history_dependent_rate(network_params_train, show_progress=show_progress)
    ## Calculate I_in_all (X) and h_target (y)
    I_in_all = zeros(g_train.n_steps+1, n_layers, N)
    for l in 1:n_layers
        I_in_all[1+g_train.delay_steps:end, l, :] = network_params_train.J * all_lambda_hdr[1:g_train.n_steps+1-g_train.delay_steps, l, :] * transpose(network_params_train.F[l]) 
    end 
    h_target = calculate_target_potential(I_in_all, rate_hdr, DEFAULT_H_RANGE, network_params_train.hidden_parameters, g_train, show_progress=show_progress)

    # Fit the kernel(s) to the target potentials
    linear_kernels = fit_linear_kernels(I_in_all, h_target, g_train; show_progress=show_progress, fitkwargs...)
    
    return linear_kernels
end

function fit_and_run_optimized_rate(network_params::ff_params{T}; network_params_train::Union{ff_params{T}, Nothing}=nothing, show_progress::Bool=false,
                                    seed_train::Union{Int,String}="train", T_train::Float64=5000.0, fitkwargs...) where T<:AbstractParameters
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    #################################################################
    ### Construct the training set                                ###
    ###     Get I_in_all (X) and h_target (y) for fitting kernels ###
    #################################################################

    if isnothing(network_params_train)
        g_train = global_parameters(
            dt = g.dt,      # ms
            T = T_train,    # ms
            delay = g.delay # ms
        )
        external_input_train = generate_gaussian_input(P, g_train, seed=seed_train)
        lambda_in_train = 30 * external_input_train # multiply by α explicitly. α=30 for Gaussian input (both SRM0 and LIF)
        network_params_train = ff_params{T}(F, G, J, lambda_in_train, hidden_parameters, out_parameters, g_train)
    else
        g_train = network_params_train.g
        g_train.dt == g.dt || throw(ArgumentError("dt mismatch between train and test! Got $(g_train.dt) (train) and $(g.dt) (test)."))
    end

    linear_kernels = fit_optimized_rate(network_params_train; show_progress=show_progress, fitkwargs...)

    # Run cascade rate model with generated kernel(s)
    return run_cascade_rate(network_params, linear_kernels, show_progress=show_progress)
end


############################
# Linear Nonlinear Cascade #
############################

function run_cascade_rate(network_params::ff_params{<:AbstractParameters}; show_progress::Bool=false, linearisation_fraction::Number=1.0, kernel_duration::Float64=100.0)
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

function run_cascade_rate(network_params::ff_params{<:AbstractParameters}, linear_kernels::AbstractArray; show_progress::Bool=false)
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
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l] * rate[1, l, :] / N; end # Initialise first time step activity into lambda
    
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-8), desc=" Cascade:", enabled=show_progress)
    for step in 2:g.n_steps+1
        for l in 1:n_layers
            I_hist = J * all_lambda_r[max(1, step-g.delay_steps+1-k_length):step-g.delay_steps, l, :] * transpose(F[l]) # shape (step-g.delay_steps, N) up to (k_length, N)
            Threads.@threads for i in 1:N
                if is_global
                    h_k[step, l, i] = sum(I_hist[:, i] .* linear_kernels[max(1, k_length-step+g.delay_steps+1):end]) # without resting potential!
                else
                    h_k[step, l, i] = sum(I_hist[:, i] .* linear_kernels[max(1, k_length-step+g.delay_steps+1):end, l, i]) # without resting potential!
                end
                rate[step, l, i] = lerps[l, i](h_k[step, l, i]) # h is relative to resting potential implicitly!
            end
            all_lambda_r[step, l+1, :] = G[l] * rate[step, l, :] / N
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
        h_recon[g.delay_steps:end, layer, :] = J * lambda_to_kappa(all_lambda_r[1:end-g.delay_steps+1, layer, :], tau, g) * transpose(F[layer])
        h_recon[:, layer, :] .+= reshape(u_rest_array, (1, N))
    end

    return h_recon, h_out_r, rate, all_lambda_r
end