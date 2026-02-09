# Relies on FunctionsSRM0.jl

######################
# Network parameters #
######################

struct ff_params_SRM0_sparse
    W_in::AbstractArray{Float64} # incoming weights, N x P
    W::AbstractArray{Float64} # layer-to-layer weights, n_layers-1 x N x N
    W_out::AbstractArray{Float64} # outgoing weights, P x N
    lambda_in::AbstractArray{Float64} # n_steps+1 x P
    
    hidden_parameters::AbstractArray{SRM0_parameters} # n_layers x N
    out_parameters::SRM0_parameters
    g::global_parameters

    # inferred parameters
    N::Int # number of neurons per layer (N_out = P)
    P::Int # number of patterns
    n_layers::Int # number of hidden layers

    # Array assertions and size inference
    function ff_params_SRM0_sparse(W_in::AbstractArray, W::AbstractArray, W_out::AbstractArray,
                              lambda_in::AbstractArray, hidden_parameters::AbstractArray{SRM0_parameters},
                              out_parameters::SRM0_parameters, g::global_parameters)
        (ndims(W) == 3 && size(W, 2) == size(W, 3)) || throw(ArgumentError("W must be a 3D array of size (n_layers-1, N, N)!"))
        n_layers, N, _ = size(W)
        n_layers += 1
        (ndims(W_in) == 2 && reverse(size(W_in)) == size(W_out) && size(W_in, 1) == N) || throw(ArgumentError("W_in and W_out must be 2D arrays of sizes (P, N) and (N, P), respectively!"))
        _, P = size(W_in)

        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must have size (n_layers, N)!"))
        (size(lambda_in) == (g.n_steps+1, P)) || throw(ArgumentError("lambda_in must have size (n_steps+1, P)!"))

        return new(W_in, W, W_out, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers)
    end
end

function generate_ff_params_SRM0_sparse(N::Int, P::Int, K::Int, n_layers::Int, lambda_in::AbstractArray; homogeneous_parameters=nothing, hidden_parameters=nothing, α::Number=1, J::Number=1, g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, seed=nothing)
    K ≤ N || throw(ArgumentError("K cannot be larger than N!"))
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

    # Generate weight matrices from 
    W_in = copy(F[1, :, :]')
    W_out = G[end, :, :] .* (J * sqrt(P) / K) # factor sqrt(P) as hidden layers receive P inputs, and output receives 1
    W = Array{Float64}(undef, n_layers-1, N, N)

    all_indices = collect(1:N)
    for layer in 1:n_layers-1
        W[layer, :, :] = J * F[layer+1, :, :]' * G[layer, :, :] / K # Include scaling of J explicitly. Normalised by K, not N!
        
        # sparsify such that number of inputs per neuron = K
        for i in 1:N
            dropped_connections = sample(all_indices, max(0, N-K), replace=false)
            W[layer, i, dropped_connections] .= 0
        end
    end
    # also sparsify output weights
    for m in 1:P
        dropped_connections = sample(all_indices, max(0, N-K), replace=false)
        W_out[m, dropped_connections] .= 0
    end

    lambda_in_scaled = α * copy(lambda_in)

    return ff_params_SRM0_sparse(W_in, W, W_out, lambda_in_scaled, hidden_parameters, out_parameters, g)
end


###################
# Spiking network #
###################

function run_spiking(network_params::ff_params_SRM0_sparse; seed=nothing, show_progress::Bool=false)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    W_in = network_params.W_in
    W = network_params.W
    W_out = network_params.W_out
    lambda_in = network_params.lambda_in
    all_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    h_srm = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_srm[1, :, :] = getproperty.(all_parameters, :u_rest)

    h_out = Array{Float64}(undef, g.n_steps+1, P)
    h_out[1, :] .= out_parameters.u_rest

    did_spike = zeros(Bool, g.n_steps+1, n_layers, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = reshape(generate_last_spikes(vcat(h_srm[1, :, :]...), vcat(all_parameters...), g), size(h_srm[1, :, :])) .+ 1 # from individual parameters
    did_spike[1, :, :] = (last_spikes_step .== 1)
    p_spikes = Array{Float64}(undef, N)
    I_in = zeros(N)
    I_out = zeros(P)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled = show_progress)
    @inbounds for step in 2:g.n_steps+1
        for l in 1:n_layers

            if step > g.delay_steps
                if l == 1
                    mul!(I_in, W_in, view(lambda_in, step-g.delay_steps, :))
                else
                    mul!(I_in, view(W, l-1, :, :), view(did_spike, step-g.delay_steps, l-1, :))
                    I_in ./= g.dt
                end
            else
                I_in .= 0
            end

            @views broadcast!(update_potential, h_srm[step, l, :], h_srm[step-1, l, :], I_in, all_parameters[l, :], g)
            p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step[l, :])*g.dt, all_parameters[l, :]) .+ h_srm[step, l, :], all_parameters[l, :])*g.dt)

            did_spike[step, l, :] = rand(N) .< p_spikes
            last_spikes_step[l, did_spike[step, l, :]] .= step
        end

        if step > g.delay_steps
            mul!(I_out, W_out, view(did_spike, step-g.delay_steps, n_layers, :))
            I_out ./= g.dt
        end # else: I_out = 0 by default 
        @views broadcast!(update_potential, h_out[step, :], h_out[step-1, :], I_out, out_parameters, g)

        next!(progress) # update progress bar
    end
    finish!(progress)


    return h_srm, h_out, did_spike
end


####################
# Generalised Rate #
####################

# NOTE: right now this takes twice as long as old implementation as rho is calculated both
# using h[step] as well as h[step-1]. This should be able to be optimised.
function run_history_dependent_rate(network_params::ff_params_SRM0_sparse; show_progress::Bool=false) # fixed version
    # Unpack variables
    W_in = network_params.W_in
    W = network_params.W
    W_out = network_params.W_out
    lambda_in = network_params.lambda_in
    all_parameters = network_params.hidden_parameters
    out_parameters = network_params.out_parameters
    g = network_params.g
    N = network_params.N
    P = network_params.P
    n_layers = network_params.n_layers

    buffer_size = Int(maximum(getproperty.(all_parameters, :s_max)) / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt
    h_0 = getproperty.(all_parameters, :u_rest) # same shape as all_parameters
    r_0 = gain(h_0, all_parameters, g) # same shape as all_parameters

    Q = initialise_Q(h_0, r_0, buffer_size, all_parameters, g) # shape (buffer_size, n_layers, N)

    r = Array{Float64}(undef, g.n_steps + 1, n_layers, N)
    r[1, :, :] .= r_0

    h_free = Array{Float64}(undef, g.n_steps+1, n_layers, N)
    h_free[1, :, :] = h_0

    h_out_r = Array{Float64}(undef, g.n_steps+1, P)
    h_out_r[1, :] .= out_parameters.u_rest

    eta_array_all = eta(age_array, all_parameters) # same shape as Q
    # exp_eta_all = exp.(eta_array_all ./ permutedims(stack([getproperty.(all_parameters, :delta)]), (3, 1, 2))) # same shape as Q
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
                if l == 1
                    mul!(I_in, W_in, view(lambda_in, step-g.delay_steps, :))
                else
                    mul!(I_in, view(W, l-1, :, :), view(r, step-g.delay_steps, l-1, :))
                end
            else
                I_in .= 0
            end

            # Update potential
            @views broadcast!(update_potential, h_free[step, l, :], h_free[step-1, l, :], I_in, all_parameters[l, :], g)
            
            exps_inst = exp.(-f(h_free[step, l, :], all_parameters[l, :])*g.dt)
            Threads.@threads for i in 1:N
                # Update buffer
                rhos_history = f(h_free[step-1, l, i] .+ eta_array_all[1:end-1, l, i], all_parameters[l, i])
                exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
                Q[2:end, l, i] .*= exps_history

                # Calculate new activity
                rhos_now = f(h_free[step, l, i] .+ eta_array_all[:, l, i], all_parameters[l, i])
                exps_now = exp.(-rhos_now .* g.dt)
                r[step, l, i] = ((1 - exps_inst[i])/g.dt) - sum((exps_now .- exps_inst[i]) .* Q[:, l, i])
            end
        end

        if step > g.delay_steps
            mul!(I_out, W_out, view(r, step-g.delay_steps, n_layers, :))
        end # else: I_out = 0 by default 
        @views broadcast!(update_potential, h_out_r[step, :], h_out_r[step-1, :], I_out, out_parameters, g)
        
        next!(progress) # update progress bar
    end
    finish!(progress)
    
    return h_free, h_out_r, r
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