# Relies on functionsSRM0.jl and multilayerNetworks.jl
using LinearAlgebra # for BLAS.ger!. in run_spiking_online

######################
# Network parameters #
######################
function generate_ff_params_tau(::Type{SRM0}, N::Int, P::Int, tau_eta::Float64,
                                n_layers::Int, lambda_in::AbstractArray;
                                homogeneous_parameters::Union{Nothing, SRM0}=nothing,
                                hidden_parameters::Union{Nothing, SRM0}=nothing,
                                α::Number=1,
                                J::Number=1,
                                g::global_parameters=DEFAULT_GLOBAL_PARAMETERS,
                                seed::Union{Nothing, Integer, AbstractString}=nothing)
    # Define eta_0 based on tau_eta
    ref_eta_0 = 20.0 # mV
    ref_tau_eta = 20.0 # ms
    eta_0 = ref_eta_0 * (ref_tau_eta / tau_eta)

    # Parameters
    out_parameters = SRM0_parameters(u_rest=0.0)
    if isnothing(hidden_parameters)
        if isnothing(homogeneous_parameters)
            hidden_parameters = generate_parameters(SRM0, (n_layers, N), g; seed, tau_eta, eta_0) # default parameters with tau_eta and eta_0 overwritten
        else
            hidden_parameters = fill(homogeneous_parameters, (n_layers, N))
        end
    else
        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must be of size (n_layers, N)!"))
    end

    # Connectivity
    F, G = generate_connectivity(P, hidden_parameters, α=α, g=g, seed=seed)
    lambda_in_scaled = α * copy(lambda_in)

    return ff_params{SRM0_parameters}(F, G, J, lambda_in_scaled, hidden_parameters, out_parameters, g)
end

###############
#   Spiking   #
###############

function run_spiking_online(network_params::ff_params{SRM0}; 
                            D::Int=10, N_sample::Int=100,
                            seed=nothing, show_progress::Bool=false)
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params

    ############################
    # Spike network parameters #

    h_s_current = getproperty.(hidden_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_s_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    lambda_s_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    p_spikes = Array{Float64}(undef, N)
    did_spike = Array{Bool}(undef, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(h_s_current, hidden_parameters, g) .+ 1 # from individual parameters
    did_spike .= last_spikes_step .== 1

    I_in_s = zeros(n_layers, N)
    I_out_s = zeros(P)

    # Initialise first time step activity into lambda
    lambda_s_buffer[1, 1, :] .= lambda_in[1, :] / J
    for l in 1:n_layers; lambda_s_buffer[1, l+1, :] = G[l] * did_spike[l, :] / g.dt / N; end 

    ####################
    # CC calculation #
    N_sample = min(N, N_sample)
    nis_sample = [1:N_sample for _ in 1:n_layers]
    ncc = n_layers * N_sample
    Nspikes = zeros(ncc)
    # D = 5
    co_delays = zeros(D+1, ncc, ncc)  # d=0..D (index d+1), pre, post
    Vbuf = Array{Bool}(undef, ncc, D+1)
    bufpos = 1

    progress = Progress(g.n_steps; desc="Spiking:", showspeed=true, dt=10, enabled=show_progress)
    # progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-7), desc="Spiking:", enabled=show_progress)
    for step in 2:g.n_steps+1
        ##########################
        # Spiking network update #

        # Get synaptic input per layer
        for l in 1:n_layers
            if step > g.delay_steps
                @views mul!(I_in_s[l, :], F[l], lambda_s_buffer[end, l, :]) # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
                @views I_in_s[l, :] .*= J
            else
                @views I_in_s[l, :] .= 0
            end
        end

        # Update neurons
        for l in 1:n_layers
            h_s_current[l, :] = broadcast(update_potential, h_s_current[l, :], I_in_s[l, :], hidden_parameters[l, :], g)
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, hidden_parameters[l, :]) .+ h_s_current[l, :], hidden_parameters[l, :])*g.dt)

            did_spike[l, :] .= rand(N) .< p_spikes
            last_spikes_step[l, did_spike[l, :]] .= step            
        end

        if step > g.delay_steps
            I_out_s = J * lambda_s_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_s_current = broadcast(update_potential, h_out_s_current, I_out_s, out_parameters, g)

        # Update lambda buffers for next iteration
        shift_first_dimension!(lambda_s_buffer, 1) # move 1 back in time 
        @views copy!(lambda_s_buffer[1, 1, :], lambda_in[step, :] / J) # = λ_0/J = external input
        for l in 1:n_layers
            lambda_s_buffer[1, l+1, :] .= G[l] * did_spike[l, :] / g.dt / N # update buffer
        end

        ##########################
        # Update CC calculation #
        ##########################
        v = reduce(vcat, (did_spike[l, nis_sample[l]] for l in 1:n_layers))
        Nspikes .+= v # update spike count for sample neurons
        # co .+= v * v' # update co-activation count for sample neurons

        # write current v into ring buffer
        @views Vbuf[:, bufpos] .= v

        # update coincidences for each delay d (0..D)
        # for delay d: compare current v with v from d steps ago
        for d in 0:D
            # column index for "d steps ago" in the ring buffer
            j = bufpos - d
            if j <= 0
                j += (D+1)
            end
            @views v_past = Vbuf[:, j]  

            co_delays[d+1, :, :] .+= v_past * v' 
        end

        # advance ring buffer position
        bufpos = (bufpos % (D+1)) + 1
            
        next!(progress) # update progress bar
    end
    finish!(progress)

    return co_delays, Nspikes
end


###############################
# Spiking and HDR and Cascade #
###############################

function run_spiking_vs_history_dependent_rate_vs_cascade_online(network_params::ff_params{SRM0}, linear_kernels::AbstractArray; seed=nothing, show_progress::Bool=false, output_all::Bool=false)
    # runs both the spiking network and two rate networks (HDR + cascade) simultaneously without storing trajectories
    
    # Unpack variables
    @unpack F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers = network_params
    
    # Argument checking
    ndims(linear_kernels) ∈ [1, 3] || throw(ArgumentError("linear_kernels must be either 1D (global) or 3D (per-neuron)!"))
    is_global = ndims(linear_kernels) == 1
    is_global || (size(linear_kernels, 2) == n_layers && size(linear_kernels, 3) == N) || throw(ArgumentError("Per-neuron linear_kernels must be of shape (k_length, n_layers, N)! Got $(size(linear_kernels)), expected (_, $n_layers, $N)."))

    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end

    CI = CartesianIndices((n_layers, N)) # iterator over all neurons
    ############################
    # Spike network parameters #

    h_s_current = getproperty.(hidden_parameters, :u_rest) # Float64; (n_layers, N)
    h_out_s_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)

    lambda_s_buffer = zeros(g.delay_steps, n_layers+1, P) # same convention as Q; index 1 is most recent

    p_spikes = Array{Float64}(undef, N)
    did_spike = Array{Bool}(undef, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(h_s_current, hidden_parameters, g) .+ 1 # from individual parameters
    did_spike .= last_spikes_step .== 1

    # Initialise first time step activity into lambda
    lambda_s_buffer[1, 1, :] .= lambda_in[1, :] / J
    for l in 1:n_layers; lambda_s_buffer[1, l+1, :] = G[l] * did_spike[l, :] / g.dt / N; end 

    I_in_s = zeros(n_layers, N)
    I_out_s = zeros(P)

    #####################################
    # History-Dependent Rate parameters #
    buffer_size = Int(maximum(getproperty.(hidden_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt

    h_r_current = copy(h_s_current) # Float64; (n_layers, N)
    h_out_r_current = copy(h_out_s_current)

    r_current = gain(h_r_current, hidden_parameters, g) # Float64; (n_layers, N)

    lambda_r_buffer = copy(lambda_s_buffer) 
    # Initialise first time step activity into lambda
    lambda_r_buffer[1, 1, :] .= lambda_in[1, :] / J
    for l in 1:n_layers; lambda_r_buffer[1, l+1, :] = G[l] * r_current[l, :] / N; end 

    Q = initialise_Q(h_r_current, r_current, buffer_size, hidden_parameters, g) # shape (buffer_size, n_layers, N)

    I_in_r = zeros(n_layers, N)
    I_out_r = zeros(P)

    # scratch arrays
    all_exps = similar(Q) # same shape as Q
    eta_array_all = Array{Float64}(undef, buffer_size, n_layers, N)
    for I in CI
        eta_array_all[:, I] = eta(age_array, hidden_parameters[I])
        rhos = f(h_r_current[I] .+ eta_array_all[:, I], hidden_parameters[I])
        all_exps[:, I] .= exp.(-rhos .* g.dt)
    end

    ######################
    # Cascade parameters #

    # Detect if kernels are oriented correctly; they should be NOT reversed with respect
    # to time for online model as it works with buffers.
    k_length = size(linear_kernels, 1)
    k_half = ceil(Int, k_length/2)
    checked_kernel = (is_global ? linear_kernels : linear_kernels[:, 1, 1])
    if sum(abs.(checked_kernel[1:k_half])) < sum(abs.(checked_kernel[min(k_half+1, k_length):end]))
        @warn "Detected reversed kernels! Reversing..."

        reverse!(linear_kernels, dims=1)
    end

    h_lin_current = zeros(n_layers, N) # Float64; (n_layers, N) # used for linear-nonlinear computation. u_rest is handled elsewhere!
    h_ref_current = getproperty.(hidden_parameters, :u_rest) # Float64; (n_layers, N) # used only for comparing directly to other methods
    h_out_ln_current = fill(out_parameters.u_rest, (P,)) # Float64; (P)
    ln_current = similar(h_lin_current)

    # Linearly interpolate the gain function of every neuron relative to their resting potential
    # i.e. lerp(0) = gain(u_rest)
    lerps = Array{Any}(undef, n_layers, N)
    gain_progress = Progress(N*n_layers, showspeed=true, dt=max(0.1, N*n_layers*1e-5), desc="Find ϕ's:", enabled=show_progress)
    update!(gain_progress, 0)
    for I in CI
        gain_i = gain(DEFAULT_H_RANGE, hidden_parameters[I], g)
        lerps[I] = linear_interpolation(DEFAULT_H_RANGE .- hidden_parameters[I].u_rest, gain_i, extrapolation_bc = Flat()) # outside region = nearest point value
        next!(gain_progress)
    end
    finish!(gain_progress)
    
    function gain_approx!(dest::AbstractArray, h_array::AbstractArray, lerps_array::AbstractArray)
        # for slices, dest should be a view not a copy!
        for I in eachindex(dest, h_array, lerps_array)
            dest[I] = lerps_array[I](h_array[I])
        end
        return dest
    end

    @views gain_approx!(ln_current, h_lin_current, lerps) # views is necessary to write in place to slice!

    lambda_ln_buffer = zeros(k_length + g.delay_steps - 1, n_layers+1, P) # LONGER BUFFER! same convention as Q; index 1 is most recent. Must be initialised as zero!
    # Initialise first time step activity into lambda
    lambda_ln_buffer[1, 1, :] .= lambda_in[1, :] / J
    for l in 1:n_layers; lambda_ln_buffer[1, l+1, :] = G[l] * ln_current[l, :] / N; end 

    I_hist = zeros(k_length, n_layers, N)
    I_ref_ln = zeros(n_layers, N)
    I_out_ln = zeros(P)

    ##############
    # Output all #
    if output_all
        h_s = Array{Float64}(undef, g.n_steps+1, n_layers, N)
        h_out_s = Array{Float64}(undef, g.n_steps+1, P)
        did_spike_all = Array{Bool}(undef, g.n_steps+1, n_layers, N)
        lambda_s = Array{Float64}(undef, g.n_steps+1, n_layers+1, P)
        h_s[1, :, :] = copy(h_s_current)
        h_out_s[1, :] = copy(h_out_s_current)
        did_spike_all[1, :, :] = copy(did_spike)
        lambda_s[1, :, :] = copy(lambda_s_buffer[1, :, :])

        h_r = similar(h_s)
        h_out_r = similar(h_out_s)
        r = similar(h_r)
        lambda_r = similar(lambda_s)
        r[1, :, :] = copy(r_current)
        h_r[1, :, :] = copy(h_r_current)
        h_out_r[1, :] = copy(h_out_r_current)
        lambda_r[1, :, :] =  copy(lambda_r_buffer[1, :, :])

        h_ln = similar(h_s)
        h_out_ln = similar(h_out_s)
        ln = similar(h_ln)
        lambda_ln = similar(lambda_s)
        h_ln[1, :, :] = copy(h_ref_current)
        h_out_ln[1, :] = copy(h_out_ln_current)
        ln[1, :, :] = copy(ln_current)
        lambda_ln[1, :, :] = copy(lambda_ln_buffer[1, :, :])
    end

    ####################
    # NMSE calculation #

    MSE_total_r = map(copy, fill(KahanMean(), n_layers, N)) # KahanMean is slightly more accurate online calculation of Mean (generally)
    MSE_total_ln = map(copy, fill(KahanMean(), n_layers, N))
    var_h_s = map(copy, fill(KahanVariance(), n_layers, N)) # variance includes mean as estimate

    FRs = map(copy, fill(KahanMean(), n_layers, N))
    FRr = map(copy, fill(KahanMean(), n_layers, N))
    FRln = map(copy, fill(KahanMean(), n_layers, N))

    # idem for out potential
    MSE_total_out_r = map(copy, fill(KahanMean(), P))
    MSE_total_out_ln = map(copy, fill(KahanMean(), P))
    var_h_out_s = map(copy, fill(KahanVariance(), P))

    # initialise for step 1
    fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
    fit!.(MSE_total_ln, (h_ref_current .- h_s_current).^2)

    fit!.(var_h_s, h_s_current)
    
    # idem for firing rates
    fit!.(FRs, did_spike ./ g.dt)
    fit!.(FRr, r_current)
    fit!.(FRln, ln_current)

    # idem for out potential
    fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
    fit!.(MSE_total_out_ln, (h_out_ln_current .- h_out_s_current).^2)

    fit!.(var_h_out_s, h_out_s_current)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc="All networks:", enabled=show_progress)
    for step in 2:g.n_steps+1
        ##########################
        # Spiking network update #

        # Get synaptic input per layer
        for l in 1:n_layers
            if step > g.delay_steps
                @views mul!(I_in_s[l, :], F[l], lambda_s_buffer[end, l, :]) # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
                @views I_in_s[l, :] .*= J
            else
                @views I_in_s[l, :] .= 0
            end
        end

        # Update neurons
        for l in 1:n_layers
            h_s_current[l, :] = broadcast(update_potential, h_s_current[l, :], I_in_s[l, :], hidden_parameters[l, :], g)
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, hidden_parameters[l, :]) .+ h_s_current[l, :], hidden_parameters[l, :])*g.dt)

            did_spike[l, :] .= rand(N) .< p_spikes
            last_spikes_step[l, did_spike[l, :]] .= step            
        end

        if step > g.delay_steps
            I_out_s = J * lambda_s_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_s_current = broadcast(update_potential, h_out_s_current, I_out_s, out_parameters, g)

        # Update lambda buffers for next iteration
        shift_first_dimension!(lambda_s_buffer, 1) # move 1 back in time 
        @views copy!(lambda_s_buffer[1, 1, :], lambda_in[step, :] / J) # = λ_0/J = external input
        for l in 1:n_layers
            lambda_s_buffer[1, l+1, :] .= G[l] * did_spike[l, :] / g.dt / N # update buffer
        end

        ##########################
        # HD Rate network update #
        
        # Update Q buffers
        shift_first_dimension!(Q, 1) # move Q buffer back one in time
        copy!(view(Q, 1, :, :), r_current) # k=0 gives activity itself, no dt! (called r_current but is actually r of previous step)

        # Get synaptic input per layer
        for l in 1:n_layers
            if step > g.delay_steps
                @views mul!(I_in_r[l, :], F[l], lambda_r_buffer[end, l, :]) # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
                @views I_in_r[l, :] .*= J
            else
                @views I_in_r[l, :] .= 0
            end
        end

        # Per-neuron update
        for I in CI
            # Update potential
            h_r_current[I] = update_potential(h_r_current[I], I_in_r[I], hidden_parameters[I], g)
            
            # Update buffer based on h[step-1]
            @views Q[2:end, I] .*= all_exps[1:end-1, I]

            # Calculate new activity
            sQ = 0.0
            exp_inst = exp(-f(h_r_current[I], hidden_parameters[I]) * g.dt)
            @simd for k in 1:buffer_size
                all_exps[k, I] = exp(-f(h_r_current[I] + eta_array_all[k, I], hidden_parameters[I]) * g.dt)
            end
            @simd for k in 1:buffer_size
                sQ += (all_exps[k, I] - exp_inst) * Q[k, I]
            end

            r_current[I] = ((1 - exp_inst)/g.dt) - sQ
        end

        if step > g.delay_steps
            I_out_r = J * lambda_r_buffer[end, end, :] * sqrt(P) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
        end
        h_out_r_current = broadcast(update_potential, h_out_r_current, I_out_r, out_parameters, g)

        # Update lambda buffers for next iteration
        shift_first_dimension!(lambda_r_buffer, 1) # move 1 back in time 
        @views copy!(lambda_r_buffer[1, 1, :], lambda_in[step, :] / J) # = λ_0/J = external input
        for l in 1:n_layers
            @views lambda_r_buffer[1, l+1, :] = G[l] * r_current[l, :] / N
        end

        ##################
        # Cascade update #

        # Get synaptic input per layer
        for l in 1:n_layers
            @views I_hist[:, l, :] = J * lambda_ln_buffer[g.delay_steps:end, l, :] * transpose(F[l]) # shape (k_length, N) with [step-1:end]=0 (initialisation!)
            if step > g.delay_steps
                @views mul!(I_ref_ln[l, :], F[l], lambda_ln_buffer[g.delay_steps, l, :]) # λ_1 is input layer; buffer[end] = h[step-g.delay_steps]
                @views I_ref_ln[l, :] .*= J
            else
                @views I_ref_ln[l, :] .= 0
            end
        end

        # Per-neuron update
        for I in CI
            # Update potential (without resting potential!)
            if is_global
                h_lin_current[I] = sum(I_hist[:, I] .* linear_kernels)
            else
                h_lin_current[I] = sum(I_hist[:, I] .* linear_kernels[:, I]) # full kernel can be used (not reversed!) when buffer is padded with zeros
            end

            # Get rate
            ln_current[I] = lerps[I](h_lin_current[I]) # h is relative to resting potential implicitly!

            # Update reference potential
            h_ref_current[I] = update_potential(h_ref_current[I], I_ref_ln[I], hidden_parameters[I], g)
        end

        # Update output
        if step > g.delay_steps
            I_out_ln = J * lambda_ln_buffer[g.delay_steps, end, :] * sqrt(P) # k_length > delay_steps, so cannot use `end`!
        end
        h_out_ln_current = broadcast(update_potential, h_out_ln_current, I_out_ln, out_parameters, g)

        # Update lambda buffers for next iteration
        shift_first_dimension!(lambda_ln_buffer, 1) # move 1 back in time 
        @views copy!(lambda_ln_buffer[1, 1, :], lambda_in[step, :] / J) # = λ_0/J = external input
        for l in 1:n_layers
            @views lambda_ln_buffer[1, l+1, :] = G[l] * ln_current[l, :] / N
        end


        
        ##############
        # Output all #
        ##############
        if output_all
            h_s[step, :, :] = copy(h_s_current)
            h_out_s[step, :] = copy(h_out_s_current)
            did_spike_all[step, :, :] = copy(did_spike)
            lambda_s[step, :, :] = copy(lambda_s_buffer[1, :, :])

            h_r[step, :, :] = copy(h_r_current)
            h_out_r[step, :] = copy(h_out_r_current)
            r[step, :, :] = copy(r_current)
            lambda_r[step, :, :] = copy(lambda_r_buffer[1, :, :])

            h_ln[step, :, :] = copy(h_ref_current)
            ln[step, :, :] = copy(ln_current)
            h_out_ln[step, :] = copy(h_out_ln_current)
            lambda_ln[step, :, :] = copy(lambda_ln_buffer[1, :, :])
        end

        ##########################
        # Update MSE calculation #
        ##########################
        # online update of mean and variance across time
        fit!.(MSE_total_r, (h_r_current .- h_s_current).^2)
        fit!.(MSE_total_ln, (h_ref_current .- h_s_current).^2)

        fit!.(var_h_s, h_s_current)

        # idem for out potential
        fit!.(MSE_total_out_r, (h_out_r_current .- h_out_s_current).^2)
        fit!.(MSE_total_out_ln, (h_out_ln_current .- h_out_s_current).^2)

        fit!.(var_h_out_s, h_out_s_current)
        
        fit!.(FRs, did_spike ./ g.dt)
        fit!.(FRr, r_current)
        fit!.(FRln, ln_current)
        
        next!(progress) # update progress bar
    end
    finish!(progress)
    
    var_h_s = var.(var_h_s) * (g.n_steps/(g.n_steps+1)) # make variance unbiased (important to follow NMSE def!)
    var_h_out_s = var.(var_h_out_s) * (g.n_steps/(g.n_steps+1))

    MSE_total_r = mean.(MSE_total_r)
    MSE_total_out_r = mean.(MSE_total_out_r)
    MSE_total_ln = mean.(MSE_total_ln)
    MSE_total_out_ln = mean.(MSE_total_out_ln)
    # NMSE = MSE ./ var_h_s (for neuron-wise normalisation)

    FRs = mean.(FRs) ./ g.dt
    FRr = mean.(FRr)
    FRln = mean.(FRln)

    # It has been verified that h_s_current is EXACTLY identical to h_s[end, :, :] from original implementation. Idem for out and rate methods
    # The NMSE on the other hand does have tiny differences (O(1e-15)) due to numerical imprecisions of online calculation

    if output_all
        return h_s, h_out_s, did_spike_all, lambda_s, h_r, h_out_r, r, lambda_r, h_ln, h_out_ln, ln, lambda_ln
    else
        return MSE_total_r, MSE_total_out_r, MSE_total_ln, MSE_total_out_ln, FRs, FRr, FRln, var_h_s, var_h_out_s
    end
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