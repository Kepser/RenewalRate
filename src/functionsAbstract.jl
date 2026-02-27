# Relies on functions.jl, functionsSRM0.jl and functionsLIF.jl
# Defines general functions that can be used for both spiking models

# Function to initialise last spiking times
function generate_last_spikes(h0::Number, N::Int, p::AbstractParameters, g::global_parameters; rng::Random.AbstractRNG=Random.default_rng())
    # Sample N times from the stationary survival distribution, returning values from 0 to -(k_max-1) = just spiked to no kernel anymore next step.
    buffer_size = Int(p.s_max / g.dt) - 1
    probs = ProbabilityWeights(ones(buffer_size+1)) # +1 as includes k=0
    
    # Fill with S(k)
    generate_S_stat!(view(probs, 1:buffer_size), h0, p, g) # k=0 to k=k_max-2
    
    # Make probability distribution
    @views probs[1:end-1] .*= gain(h0, p, g) * g.dt 
    @views probs[end] = 1 - sum(probs[1:end-1]) # replace entry at k_max-1 with all entries from k_max-1 to infinity

    # Sample 
    return -sample(rng, 0:buffer_size, probs, N) 
end
function generate_last_spikes(h0::AbstractArray{<:Number}, p::AbstractArray{<:AbstractParameters}, g::global_parameters; rng::Random.AbstractRNG=Random.default_rng())
    # Sample once per neuron from their neuron-specific stationary survival distribution, returning values from 0 to -(k_max-1).
    size(h0) == size(p) || throw(ArgumentError("h0 and p must be of the same size! Found $(size(h0)) and $(size(p))."))
    
    buffer_size = Int(maximum(getproperty.(p, :s_max)) / g.dt) - 1 # maximum k_max-1
    probs = ProbabilityWeights(ones(buffer_size+1)) # +1 as includes k=0

    last_spikes_step = Array{Int}(undef, size(h0))

    @inbounds for I in eachindex(h0, p)
        # Fill with S(k)
        generate_S_stat!(view(probs, 1:buffer_size), h0[I], p[I], g) # k=0 to k=k_max-2
        
        # Make probability distribution
        @views probs[1:end-1] .*= gain(h0[I], p[I], g) * g.dt 
        @views probs[end] = 1 - sum(probs[1:end-1]) # replace entry at k_max-1 with all entries from k_max-1 to infinity

        # Sample
        last_spikes_step[I] = -sample(rng, 0:buffer_size, probs)
    end

    return last_spikes_step
end

function initialise_Q(h0::Number, r0::Number, buffer_size::Int, p::AbstractParameters, g::global_parameters)
    # NOTE: ASSUMES THAT r0 = gain(h0)!!! (For computational gain with broadcasting)
    # buffer_size = k_max - 1
    # Calculates Q(m|0) = A S(m-1|0) for m=1 to m=k_max-1

    Q = generate_S_stat(h0, p, g, output_size=buffer_size)
    Q .*= r0
    return Q # dt not included!
end
function initialise_Q(h0::AbstractArray, r0::AbstractArray, buffer_size::Int, p::AbstractArray{<:AbstractParameters}, g::global_parameters)
    size(h0) == size(p) || throw(ArgumentError("h0 and p must be of the same size! Found $(size(h0)) and $(size(p))."))
    size(h0) == size(r0) || throw(ArgumentError("h0 and r0 must be of the same size! Found $(size(h0)) and $(size(r0))."))
    
    Q = Array{Float64}(undef, buffer_size, size(h0)...) # allocate output array

    # Compute Q for each neuron
    @inbounds for I in eachindex(h0) 
        generate_S_stat!(view(Q, :, I), h0[I], p[I], g)
        @views Q[:, I] .*= r0[I]
    end

    return Q
end