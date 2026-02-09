# Relies on FunctionsSRM0.jl

struct sn_params_SRM0
    I_ext::Array{Float64} # n_steps+1
    parameters::SRM0_parameters
    g::global_parameters    
    N::Int

    # Array assertions
    function sn_params_SRM0(I_ext::Array{Float64}, parameters::SRM0_parameters, g::global_parameters; N::Int=1)
        (size(I_ext) == (g.n_steps+1,)) || throw(ArgumentError("I_ext must have size (n_steps+1,)!"))

        return new(I_ext, parameters, g, N)
    end
end

###################
# Spiking network #
###################

function run_single_spiking(simulation_params::sn_params_SRM0; seed=nothing, show_progress::Bool=false)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g
    N = simulation_params.N

    h_srm = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h_srm[1] = parameters.u_rest

    did_spike = zeros(Bool, g.n_steps+1, N)
    # Generate spike distribution at end of step=1 (lss=1 to lss=-(k_max-2))
    last_spikes_step = generate_last_spikes(h_srm[1], N, parameters, g) .+ 1 # all same parameters
    did_spike[1, :] = (last_spikes_step .== 1)
    p_spikes = Array{Float64}(undef, N)

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, N*g.n_steps*1e-7), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        I = (step > g.delay_steps) ? I_ext[step-g.delay_steps] : 0.0
        h_srm[step] = update_potential(h_srm[step-1], I, parameters, g)
        p_spikes = 1.0 .- exp.(-f(eta((step .- last_spikes_step)*g.dt, parameters) .+ h_srm[step], parameters)*g.dt)

        did_spike[step, :] = rand(N) .< p_spikes
        last_spikes_step[did_spike[step, :]] .= step
        
        next!(progress) # update progress bar
    end
    finish!(progress)


    return h_srm, did_spike
end

####################
# Generalised Rate #
####################

function run_single_history_dependent_rate(simulation_params::sn_params_SRM0; show_progress::Bool=false)
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g 
    # implicitly N = 1

    buffer_size = Int(parameters.s_max / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt
    h_0 = parameters.u_rest
    r_0 = gain(h_0, parameters, g)

    Q = initialise_Q(h_0, r_0, buffer_size, parameters, g) # shape (buffer_size,)

    h_free = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h_free[1] = h_0

    r = Array{Float64}(undef, g.n_steps+1)
    r[1] = r_0
    eta_array_all = eta(age_array, parameters) # same shape as Q

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, g.n_steps*1e-4), desc="Hist.Dep:", enabled = show_progress)
    for step in 2:g.n_steps+1
        # Step 1: Update potential
        I = (step > g.delay_steps) ? I_ext[step-g.delay_steps] : 0.0
        h_free[step] = update_potential(h_free[step-1], I, parameters, g)

        # Step 2: Update Q distribution (see notes below)
        Q = circshift(Q, (1)) # move 1 back in time 
        Q[1] = r[step-1] # k=0 gives activity itself, no dt!
        
        rhos_history = f(h_free[step-1] .+ eta_array_all[1:end-1], parameters)
        exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
        Q[2:end] .*= exps_history

        # Step 3: Calculate new activity
        rhos_now = f(h_free[step] .+ eta_array_all, parameters)
        exps_now = exp.(-rhos_now .* g.dt)
        exps_inst = exp(-f(h_free[step], parameters)*g.dt)
        r[step] = ((1 - exps_inst)/g.dt) - sum((exps_now .- exps_inst) .* Q)
        
        next!(progress) # update progress bar
    end
    finish!(progress)


    return h_free, r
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


#####################
# Conventional Rate #
#####################

function run_single_ordinary_rate(simulation_params::sn_params_SRM0; show_progress::Bool=false)
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g
    # implicitly N = 1

    gain_i = gain(DEFAULT_H_RANGE, parameters, g)
    lerp = linear_interpolation(DEFAULT_H_RANGE, gain_i, extrapolation_bc = Flat()) # outside region = nearest point value

    h_free = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h_free[1] = parameters.u_rest

    rate = Array{Float64}(undef, g.n_steps+1)
    rate[1] = lerp(h_free[1])

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, g.n_steps*1e-4), desc="Ordinary:", enabled = show_progress)
    for step in 2:g.n_steps+1
        I = (step > g.delay_steps) ? I_ext[step-g.delay_steps] : 0.0
        h_free[step] = update_potential(h_free[step-1], I, parameters, g)
        rate[step] = lerp(h_free[step])
        
        next!(progress) # update progress bar
    end
    finish!(progress)


    return h_free, rate
end

############################
# Linear Nonlinear Cascade #
############################

function run_single_cascade_rate(simulation_params::sn_params_SRM0; show_progress::Bool=false, linearisation_fraction::Number=1.0)
    # Warning: Does not reconstruct h from input!
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g
    # implicitly N = 1

    # linearly interpolate gain function relative to resting potential
    # i.e. lerp(0) = gain(u_rest)
    gain_i = gain(DEFAULT_H_RANGE, parameters, g)
    lerp = linear_interpolation(DEFAULT_H_RANGE .- parameters.u_rest, gain_i, extrapolation_bc = Flat()) # outside region = nearest point value

    # Numerically find the linear response of every neuron
    lr_length = round(Int, 200 / g.dt)
    lr_length = min(g.n_steps+1, lr_length)
    g_LR = global_parameters(
        dt = g.dt,   # ms
        T = g.dt*(lr_length-1), # ms
        delay = g.delay-g.dt # ms
    )
    dI = 0.1 # mV

    h_LR = parameters.u_rest + linearisation_fraction*(parameters.theta - parameters.u_rest) 
    G_est = reverse(estimate_linear_response(h_LR, dI, parameters, g_LR)) # reverse for simplicity later; size (lr_length)

    h_k = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h_k[1] = 0 # u_rest is handled separetely

    rate = Array{Float64}(undef, g.n_steps+1)
    rate[1] = lerp(h_k[1])

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, g.n_steps*1e-4), desc=" Cascade:", enabled = show_progress)
    for step in 2:g.n_steps+1
        I_hist = I_ext[max(1, step-g.delay_steps+1-lr_length):step-g.delay_steps] # shape (step-g.delay_steps,) up to (lr_length,)
        h_k[step] = sum(I_hist .* G_est[max(1, lr_length-step+g.delay_steps+1):end]) # without resting potential!
        rate[step] = lerp(h_k[step]) # h is relative to resting potential implicitly!
        
        next!(progress) # update progress bar
    end
    finish!(progress)

    return h_k, rate
end

function estimate_linear_response_h(I0::Number, dI::Number, p::SRM0_parameters, g::global_parameters)
    # Run single integral equation for a STEP input to estimate linear response kernel
    # Potential starts at I0 and step makes it increase to I0 + dI 

    buffer_size = Int(p.s_max / g.dt) - 1 # -1, as eta(s_max) is never evaluated
    age_array = (1:buffer_size)*g.dt
    r_0 = gain(I0, p, g)

    Q = initialise_Q(I0, r_0, buffer_size, p, g) # shape (buffer_size)

    r = Array{Float64}(undef, g.n_steps + 1)
    r[1] = r_0

    h_free = Array{Float64}(undef, g.n_steps+1)
    h_free[1] = I0

    I = (I0 + dI - p.u_rest)*ones(g.n_steps + 1) # subtract u_rest as it gets added automatically to h_free
    # I[g.delay_steps:end] .+= dI 

    eta_array_all = eta(age_array, p) # same shape as Q

    for step in 2:g.n_steps+1
        # Step 1: Update potential
        I_in = step > g.delay_steps ? I[step-g.delay_steps] : I[1]
        h_free[step] = update_potential(h_free[step-1], I_in, p, g)

        # Step 2: Update Q distribution (see notes below)
        Q = circshift(Q, (1)) # move 1 back in time 
        Q[1] = r[step-1] # k=0 gives activity itself, no dt!
        
        exps_inst = exp(-f(h_free[step], p)*g.dt)
        
        rhos_history = f(h_free[step-1] .+ eta_array_all[1:end-1], p)
        exps_history = exp.(-rhos_history * g.dt) # final nonzero entry not needed
        Q[2:end] .*= exps_history

        # Step 3: Calculate new activity
        rhos_now = f(h_free[step] .+ eta_array_all, p)
        exps_now = exp.(-rhos_now .* g.dt)
        r[step] = ((1 - exps_inst)/g.dt) - sum((exps_now .- exps_inst) .* Q)
    end

    gain_i = gain(DEFAULT_H_RANGE, p, g)
    lerp_inv = linear_interpolation(gain_i, DEFAULT_H_RANGE, extrapolation_bc = Flat()) # outside region = nearest point value
    h_target = lerp_inv(r)

    G_est = zeros(g.n_steps)
    G_est = diff(h_target)
    
    G_est /= sum(G_est)
    
    return G_est
end

function run_single_cascade_rate(simulation_params::sn_params_SRM0, linear_kernel::AbstractArray; show_progress::Bool=false)
    # Warning: Does not reconstruct h from input!
    # Unpack variables
    I_ext = simulation_params.I_ext
    parameters = simulation_params.parameters
    g = simulation_params.g
    # implicitly N = 1

    # linearly interpolate gain function relative to resting potential
    # i.e. lerp(0) = gain(u_rest)
    gain_i = gain(DEFAULT_H_RANGE, parameters, g)
    lerp = linear_interpolation(DEFAULT_H_RANGE .- parameters.u_rest, gain_i, extrapolation_bc = Flat()) # outside region = nearest point value

    lr_length = length(linear_kernel)
    
    h_k = Array{Float64}(undef, g.n_steps+1) # all neurons have same input potential
    h_k[1] = 0 # u_rest is handled separetely

    rate = Array{Float64}(undef, g.n_steps+1)
    rate[1] = lerp(h_k[1])

    progress = Progress(g.n_steps, showspeed=true, dt=max(0.1, g.n_steps*1e-4), desc=" Spiking:", enabled = show_progress)
    for step in 2:g.n_steps+1
        I_hist = I_ext[max(1, step-g.delay_steps+1-lr_length):step-g.delay_steps] # shape (step-g.delay_steps,) up to (lr_length,)
        h_k[step] = sum(I_hist .* linear_kernel[max(1, lr_length-step+g.delay_steps+1):end]) # without resting potential!
        rate[step] = lerp(h_k[step]) # h is relative to resting potential implicitly!
        
        next!(progress) # update progress bar
    end
    finish!(progress)


    return h_k, rate
end