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

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, P*N*n_layers*g.n_steps*1e-9), desc=" Spiking:", enabled=show_progress)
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
    for l in 1:n_layers; all_lambda_r[1, l+1, :] = G[l, :, :] * r[1, l, :] / N; end # Initialise first time step activity into lambda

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
                mul!(I_in, transpose(view(F, l, :, :)), view(all_lambda_r, step-g.delay_steps, l, :)) # λ_1 is input layer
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



