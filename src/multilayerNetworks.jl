# Relies on functionsSRM0.jl

######################
# Network parameters #
######################

struct ff_params{T<:AbstractParameters}
    F::Array{Float64, 3} # incoming weights, n_layers x P x N
    G::Array{Float64, 3} # outgoing weights, n_layers x P x N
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
    function ff_params{T}(F::AbstractArray{<:Number, 3}, G::AbstractArray{<:Number, 3}, J::Number, lambda_in::AbstractArray{<:Number, 2},
                            hidden_parameters::AbstractArray{T, 2}, out_parameters::T, g::global_parameters) where T<:AbstractParameters
        size(F) == size(G) || throw(ArgumentError("F and G must have the same size!"))
        n_layers, P, N = size(F)

        size(hidden_parameters) == (n_layers, N) || throw(ArgumentError("hidden_parameters must have size (n_layers, N)!"))
        (size(lambda_in) == (g.n_steps+1, P)) || throw(ArgumentError("lambda_in must have size (n_steps+1, P)!"))

        return new(F, G, J, lambda_in, hidden_parameters, out_parameters, g, N, P, n_layers)
    end
end

function generate_parameters(::Type{SRM0}, dims::Dims, g::global_parameters; seed::Union{Nothing, Integer, AbstractString}=nothing)
    # Define distributions to sample parameters from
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
        params[I] = SRM0_parameters(abs = rand(abs_dist), u_rest = rand(u_rest_dist), delta = rand(delta_dist),
                                    theta = rand(theta_dist), rho_0 = rand(rho_0_dist), tau_eta = 20.0, s_max = 80.0)
    end
    return params
end
function generate_parameters(T::Type{<:AbstractLIF}, dims::Dims, g::global_parameters; seed::Union{Nothing, Integer, AbstractString}=nothing)
    # Define distributions to sample parameters from
    abs_dist = Truncated(Normal(5, 1), 3, 10)
    u_rest_dist = Truncated(Normal(10, 3), 0, 15)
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
            params[I] = LIF_parameters_discrete(k_abs = round(Int, rand(abs_dist) / g.dt), u_rest = rand(u_rest_dist), u_reset = rand(u_reset_dist), delta = rand(delta_dist),
                                                theta = rand(theta_dist), rho_0 = rand(rho_0_dist), k_max = round(Int, 40.0 / g.dt))
        end
    else
        for I in CartesianIndices(params)
            params[I] = LIF_parameters(abs = rand(abs_dist), u_rest = rand(u_rest_dist), u_reset = rand(u_reset_dist), delta = rand(delta_dist),
                                       theta = rand(theta_dist), rho_0 = rand(rho_0_dist), s_max = 40.0)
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