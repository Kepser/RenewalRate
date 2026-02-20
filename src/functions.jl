##########################
# Core utility functions #
##########################

const DEFAULT_H_RANGE = collect(-10:0.5:60)

struct global_parameters
    dt::Float64 # ms
    T::Float64 # ms
    delay::Float64 # ms

    # inferred variables
    n_steps::Int64
    delay_steps::Int64

    # Set default parameters
    function global_parameters(; # ; turns args into kwargs
        dt::Float64 = 0.1, # ms
        T::Float64 = 10.0, # ms
        delay::Float64 = 1.0 # ms = maximum dt used
        )

        n_steps = Int(round(T / dt))
        T = dt*n_steps # to force T to be a multiple of dt
        delay_steps = max(1, Int(round(delay/dt)))
        delay = dt*delay_steps

        return new(dt, T, delay, n_steps, delay_steps)
    end
end

Base.broadcastable(x::global_parameters) = Ref(x) # Allow broadcasting over this struct as if it were a scalar (automatically handles single instance vs array of instance)
const DEFAULT_GLOBAL_PARAMETERS = global_parameters()

abstract type AbstractParameters end

###########################
# Connectivity generation #
###########################

function generate_patterns(P, N)
    xi = rand([-1.0, 1.0], (P, N)) # This generates in order of P numbers for each i in N; changing N does not change embedding for neurons if P is constant.
    return xi
end

function generate_patterns(P, N, M)
    xi = rand([-1.0, 1.0], (P, N+M))
    xi_1 = xi[:, 1:N]
    xi_2 = xi[:, N+1:end]
    return xi_1, xi_2
end

function generate_connectivity(P::Int, hidden_parameters::AbstractArray{<:AbstractParameters}; α::Number=1, g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, seed=nothing)
    if !isnothing(seed) # reset seed such that first layer embedding is independent of N for same seed
        Random.seed!(seed)
    end

    n_layers, N = size(hidden_parameters)

    # Connectivity
    F = [Array{Float64}(undef, N, P) for _ in 1:n_layers]
    G = [Array{Float64}(undef, P, N) for _ in 1:n_layers]
    for l in 1:n_layers
        F_l = generate_patterns(P, N)
        G[l] = copy(F_l) # Recoding
        F[l] = copy(transpose(F_l))
    end

    # Scale weights based on parameters
    b = [mean(G[l], dims=2)[:, 1] for l in 1:n_layers]
    c = [Array{Float64}(undef, P) for _ in 1:n_layers]
    for layer in 1:n_layers
        for m in 1:P
            if P ≥ 2
                G[layer][m, :] .-= (sum(b[layer]) - b[layer][m]) / (P-1) # subract mean of patterns ν ≠ μ
            end
            gains = gain(getproperty.(hidden_parameters[layer, :], :u_rest) .+ α * F[layer][:, m], hidden_parameters[layer, :], g)
            c[layer][m] = (mean(F[layer][:, m] .* gains) - b[layer][m]*mean(gains)) / α
            G[layer][m, :] ./= c[layer][m]
        end
        all(c[layer] .> 0) || throw(ErrorException("Normalisation error occurred when generating connectivity. Try increasing N"))
    end
    
    return F, G
end

function lambda_to_kappa(lambda::AbstractArray, tau::Number, g::global_parameters)
    # lambda is shape (T, ...)
    # kappa is low-pass of lambda

    tail_shape = Base.tail(size(lambda))  # drops the first dimension

    # Create output array
    result = Array{Float64}(undef, size(lambda)...)

    ndims(lambda) == 1 ? result[1:g.delay_steps] .= 0 : result[1:g.delay_steps, ntuple(d -> Colon(), ndims(lambda)-1)...] .= 0 # set all initial values to zero

    # Iterate over trailing dimensions
    for I in CartesianIndices(tail_shape)
        lambda_i = view(lambda, :, I)  # This is a vector of length T

        for step in (g.delay_steps+1):size(lambda)[1]
            result[step, I] = result[step-1, I] + g.dt/tau * (-result[step-1, I] + lambda_i[step-g.delay_steps])
        end
    end

    return result
end

function shift_first_dimension!(x::AbstractArray, shift::Int)
    tail_shape = Base.tail(size(x))  # drops the first dimension

    # Iterate over trailing dimensions
    for I in CartesianIndices(tail_shape)
        circshift!(view(x, :, I), shift) # shift along first dimension
    end
    return x # optional
end

########################
# Performance measures #
########################
function MSE(x, y)
    # For x and y of shape (n_steps, ...), compute MSE across first dimension which is dropped
    size(x) == size(y) || throw(ArgumentError("x and y must have the same shape"))
    temp = mean((x .- y).^2, dims=(1)) # compute MSE
    return temp[1, ntuple(_ -> Colon(), ndims(temp)-1)...] # drop first dimension
end

function NMSE(x, y)
    # For x and y of shape (n_steps, ...), compute NMSE across first dimension which is dropped
    # x must be the reference signal
    size(x) == size(y) || throw(ArgumentError("x and y must have the same shape"))
    temp = mean((x .- y).^2, dims=(1)) ./ var(x, dims=(1), corrected=false) # compute NMSE (biased variance necessary!)
    return temp[1, ntuple(_ -> Colon(), ndims(temp)-1)...] # drop first dimension
end

function R2(x, y)
    # For x and y of shape (n_steps, ...), compute R^2 along first dimension
    size(x) == size(y) || throw(ArgumentError("x and y must have the same shape"))
    output_shape = Base.tail(size(x))  # drops the first dimension

    # Create output array
    result = Array{Float64}(undef, output_shape...)

    # Iterate over trailing dimensions
    for I in CartesianIndices(output_shape)
        xi = view(x, :, I)  # This is a vector of length T
        yi = view(y, :, I)
        result[I] = cor(xi, yi)
    end

    return result
end

####################
# Neuron functions #
####################

function update_potential(h_prev, I_in, p::AbstractParameters, g::global_parameters)
    # Differential equation for tau=p.tau_mem
    return h_prev + g.dt/p.tau_mem * (p.u_rest - h_prev + I_in)
end
function update_potential(h_prev, I_in, tau::Number, p::AbstractParameters, g::global_parameters)
    # Differential equation for arbitrary tau
    return h_prev + g.dt/tau * (p.u_rest - h_prev + I_in)
end