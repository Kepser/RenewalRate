# Relies on functionsSRM0.jl and functionsLIF.jl

struct sn_params{T<:AbstractParameters}
    I_ext::Array{Float64, 1} # n_steps+1
    parameters::T
    g::global_parameters    
    N::Int

    # Array assertions
    function sn_params{T}(I_ext::AbstractArray{<:Number, 1}, parameters::T, g::global_parameters; N::Int=1) where T<:AbstractParameters
        (size(I_ext) == (g.n_steps+1,)) || throw(ArgumentError("I_ext must have size (n_steps+1,)!"))

        return new(I_ext, parameters, g, N)
    end
    function sn_params(I_ext::AbstractArray{<:Number, 1}, parameters::T, g::global_parameters; N::Int=1) where T<:AbstractParameters
        return sn_params{T}(I_ext, parameters, g, N=N)
    end
end