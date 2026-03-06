# Relies on functions.jl

####################
# Input generation #
####################

function generate_gaussian_input(P::Int, g::global_parameters; seed=nothing)
    # Uncorrelated input
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end

    lambda_in = Matrix{Float64}(undef, g.n_steps+1, P)
    for step in 1:g.n_steps+1
        lambda_in[step, :] = randn(P) / (sqrt(P)*sqrt(g.dt)) # such that Δh ∼ N(0, Δt) under Euler integration
    end
    return lambda_in
end

function generate_step_input(P::Int, g::global_parameters; onset_time::Number=0.0, step_duration::Number=1.0, seed=nothing)
    # Generate a step in all directions
    onset_step = round(Int, onset_time/g.dt) + 1
    offset_step = round(Int, (onset_time + step_duration) / g.dt)
    offset_step = min(offset_step, g.n_steps+1)
    
    lambda_in = zeros(g.n_steps+1, P)
    lambda_in[onset_step:offset_step, :] .= 1 / sqrt(P)
    return lambda_in
end

function generate_1D_step_input(P::Int, g::global_parameters; onset_time::Number=0.0, step_duration::Number=1.0, seed=nothing)
    # Generate a step in one random direction 
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    
    onset_step = round(Int, onset_time/g.dt) + 1
    offset_step = round(Int, (onset_time + step_duration) / g.dt)
    offset_step = min(offset_step, g.n_steps+1)
    
    lambda_in = zeros(g.n_steps+1, P)
    selected_dir = sample(1:P, 1)
    lambda_in[onset_step:offset_step, selected_dir] .= 1
    return lambda_in
end

function generate_multistep_input(P::Int, g::global_parameters;  onset_time::Number=0.0, step_duration::Number=50.0, seed=nothing)
    # A new direction input every x ms
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end

    onset_step = round(Int, onset_time/g.dt) + 1
    n_step_inputs = Int(floor((g.T - onset_time) / step_duration)) + 1
    step_boundaries = onset_step .+ collect(0:n_step_inputs)*round(Int, step_duration/g.dt)
    step_boundaries[end] = g.n_steps + 1

    lambda_in = zeros(g.n_steps+1, P)
    for i_step in 1:n_step_inputs
        embedding = 2*rand(P) .- 1 # uniform -1 to 1
        for mu in 1:P
            lambda_in[step_boundaries[i_step]:step_boundaries[i_step+1], mu] .= embedding[mu] /sqrt(P) #*sqrt(3/P)
        end
        # sqrt(3) = 1/std(unif(-1, 1))
        # While multiplying by sqrt(3) gives same distribution of input as gaussian input,
        # the step input stays at high values for longer making it behave very differently.
        # Empirically it is found to work better without the sqrt(3) normalisation 
    end
    return lambda_in
end

function generate_intermediate_step_to_gaussian_input(P::Int, g::global_parameters;  onset_time::Number=0.0, gaussian_time::Number=1.0, first_step_duration::Number=1.0, seed=nothing)
    # A new direction input every x ms
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end

    onset_step = round(Int, onset_time/g.dt) + 1
    gaussian_step = round(Int, gaussian_time/g.dt) + 1
    change_length = gaussian_step - onset_step
    first_step_length = round(Int, first_step_duration/g.dt)
    n_step_inputs = floor(Int, 2*change_length/first_step_length)
    step_lengths = round.(Int, first_step_length*(1:-(1/n_step_inputs):(1/n_step_inputs)))

    step_boundaries = Array{Int}(undef, n_step_inputs + 1)
    step_boundaries[1] = onset_step
    step_boundaries[2:end] = onset_step .+ cumsum(step_lengths)

    lambda_in = zeros(g.n_steps+1, P)
    for i_step in 1:n_step_inputs
        # embedding = (rand(P) .> 0.5)*2 .- 1 # array of +- 1
        # embedding = 2*rand(P) .- 1 # uniform -1 to 1
        embedding = randn(P) # gaussian distributed
        for mu in 1:P
            # lambda_in[step_boundaries[i_step]:step_boundaries[i_step+1], mu] .= embedding[mu] *sqrt(3/P) # for uniform dist (sqrt(3) = 1/std(unif(-1, 1)))
            lambda_in[step_boundaries[i_step]:step_boundaries[i_step+1], mu] .= embedding[mu] *sqrt(1/(P*g.dt*step_lengths[i_step])) # for gaussian dist
        end
    end
    # rest is gaussian
    lambda_in[step_boundaries[end]:end, :] = randn(size(lambda_in[step_boundaries[end]:end, :])) * sqrt(1/(P*g.dt))
    return lambda_in
end

function generate_multistep_to_gaussian_input(P::Int, g::global_parameters;  onset_time::Number=0.0, gaussian_time::Number=1.0, step_duration::Number=1.0, seed=nothing)
    # A new direction input every x ms
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end

    onset_step = round(Int, onset_time/g.dt) + 1
    gaussian_step = round(Int, gaussian_time/g.dt) + 1
    duration_step = round(Int, step_duration/g.dt)

    n_step_inputs = ceil(Int, (gaussian_step-onset_step) / duration_step)
    step_boundaries = onset_step .+ collect(0:n_step_inputs)*duration_step
    if step_boundaries[end] > (g.n_steps+1)
        step_boundaries[end] = g.n_steps+1
    end


    lambda_in = zeros(g.n_steps+1, P)
    for i_step in 1:n_step_inputs
        embedding = 2*rand(P) .- 1
        for mu in 1:P
            lambda_in[step_boundaries[i_step]:step_boundaries[i_step+1], mu] .= embedding[mu] * sqrt(3/P) # for uniform dist
            # lambda_in[step_boundaries[i_step]:step_boundaries[i_step+1], mu] .= embedding[mu] * sqrt(1/(P*step_duration)) # for gaussian dist
        end
    end
    # rest is gaussian
    lambda_in[step_boundaries[end]:end, :] = randn(size(lambda_in[step_boundaries[end]:end, :])) * sqrt(1/(P*g.dt))
    return lambda_in
end

function generate_1D_step_to_gaussian_input(P::Int, g::global_parameters, step_heights::AbstractArray; onset_time::Number=0.0, step_duration::Number=1.0, seed=nothing)
    # Steps with predefined step heights in one randomly selected direction.
    # After all steps have been performed, input becomes gaussian in that direction.
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end

    onset_step = round(Int, onset_time/g.dt) + 1
    duration_step = round(Int, step_duration/g.dt)
    max_n_steps = ceil(Int, (g.n_steps-onset_step) / duration_step)
    n_step_inputs = min(length(step_heights), max_n_steps)
    step_boundaries = onset_step .+ collect(0:n_step_inputs)*duration_step
    step_boundaries[step_boundaries .> (g.n_steps+1)] .= g.n_steps+1

    # Define steps
    lambda_in = zeros(g.n_steps+1, P)
    selected_dir = sample(1:P, 1)
    for i_step in 1:n_step_inputs
        lambda_in[step_boundaries[i_step]:step_boundaries[i_step+1], selected_dir] .= step_heights[i_step]
    end

    # Rest is gaussian
    lambda_in[step_boundaries[end]:end, selected_dir] = 0.6 .+ 0.6*randn(size(lambda_in[step_boundaries[end]:end, selected_dir])) * sqrt(1/g.dt)
    
    return lambda_in
end

function generate_fourier_input(P::Int, g::global_parameters; decay_rate::Number=1.0, seed=nothing)
    # Uncorrelated input
    if !isnothing(seed)
        Random.seed!(seed) # Set seed if specified
    end
    
    lambda_in = Matrix{Float64}(undef, g.n_steps+1, P)
    for m in 1:P
        amplitudes = [1 / max(f, 1)^decay_rate for f in 0:g.n_steps]
        amplitudes[1] = 0 # no offset

        phases = 2π .* rand(g.n_steps+1) # random phases
        spectrum = amplitudes .* exp.(1im .* phases)

        lambda_in[:, m] = real(ifft(spectrum)) # Inverse FFT to get time-domain signal
    end
    lambda_in ./= std(lambda_in) * sqrt(P * g.dt)
    return lambda_in
end
####################
# End of functions #
####################