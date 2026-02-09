using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using RenewalRate
using JLD2
using DataFrames

function generate_ff_params_SRM0_tau(N::Int, P::Int, tau_eta::Float64, n_layers::Int, lambda_in::AbstractArray; homogeneous_parameters=nothing, hidden_parameters=nothing, α::Number=1, J::Number=1, g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, seed=nothing)
    if seed !== nothing
        Random.seed!(seed) # Set seed if specified
    end
    
    all_parameters = Array{SRM0_parameters}(undef, n_layers, N)
    out_parameters = SRM0_parameters(u_rest=0.0)

    if isnothing(hidden_parameters) && isnothing(homogeneous_parameters)    
        # Define distributions to sample parameters from
        abs_dist = Truncated(Normal(5, 1), 3, 10)
        u_rest_dist = Truncated(Normal(10, 3), 0, 15)
        delta_dist = Truncated(Normal(4, 0.75), 0.75, 5)
        theta_dist = Truncated(Normal(22, 1), 20, 30)
        rho_0_dist = Truncated(Normal(1, 0.25), 0.5, 1.5)

        ref_eta_0 = 20.0 # mV
        ref_tau_eta = 20.0 # ms

        eta_0 = ref_eta_0 * (ref_tau_eta / tau_eta)

        for l in 1:n_layers
            for i in 1:N
                all_parameters[l, i] = SRM0_parameters(abs = rand(abs_dist), u_rest = rand(u_rest_dist), delta = rand(delta_dist),
                                                         theta = rand(theta_dist), rho_0 = rand(rho_0_dist), tau_eta=tau_eta, eta_0=eta_0, s_max = 80.0)
            end
        end
    elseif isnothing(homogeneous_parameters) 
        all_parameters = hidden_parameters
    else
        fill!(all_parameters, homogeneous_parameters)
    end

    if seed !== nothing # reset seed such that first layer embedding is independent of N for same seed
        Random.seed!(seed)
    end

    # Connectivity
    F = Array{Float64}(undef, n_layers, P, N)
    G = Array{Float64}(undef, n_layers, P, N)
    for l in 1:n_layers
        F_l = generate_patterns(P, N)
        G[l, :, :] = F_l # Recoding
        F[l, :, :] = F_l
    end

    # Scale weights based on parameters
    b = mean(G, dims=3)[:, :, 1]
    c = Array{Float64}(undef, n_layers, P)
    for layer in 1:n_layers
        for m in 1:P
            if P ≥ 2
                G[layer, m, :] .-= (sum(b[layer, :]) - b[layer, m]) / (P-1) # subract mean of patterns ν ≠ μ
            end
            gains = gain(getproperty.(all_parameters[layer, :], :u_rest) .+ α * F[layer, m, :], all_parameters[layer, :], g)
            c[layer, m] = (mean(F[layer, m, :] .* gains) - b[layer, m]*mean(gains)) / α
            G[layer, m, :] ./= c[layer, m]
        end
    end
    all(c .> 0) || throw(ArgumentError("Normalisation error! Try increasing N"))

    lambda_in_scaled = α * copy(lambda_in)

    return ff_params_SRM0(F, G, J, lambda_in_scaled, all_parameters, out_parameters, g)
end

function get_stats(values::AbstractArray{Float64})
    # calculate mean and std across neurons for 2d arrays
    @assert ndims(values) == 2
    μ = mean(values, dims=(2))[:, 1]
    σ = std(values, dims=(2))[:, 1]
    return μ, σ
end

function get_stats(values::AbstractArray{Float64}, values_out::AbstractArray{Float64})
    μ, σ = get_stats(values)
    μ_out, σ_out = mean(values_out), std(values_out)
    return [μ..., μ_out], [σ..., σ_out]
end

P = 20
N = 8000
n_layers = 3

# Note: Multistep input is robust against chaning dt and T (not P)
# Neuron embedding and parameters are robust to chaning N (if n_layers=1) (not P)

g = global_parameters(
    dt = 1.0,   # ms
    T = 10000.0,  # ms
    delay = 1.0 # ms, should be at least max(dt) in simulation
)
t_array = g.dt*range(0, g.n_steps)


println("Generating parameters for P=$P, N=$N...")
external_input = generate_gaussian_input(P, g, seed=1)


c_array = [0.0, 0.5, 1.0, 1.5, 2.0]
tau_array = [10.0, 20.0, 40.0]
n_c = length(c_array)
n_tau = length(tau_array)

results = DataFrame(
    c = Float64[],
    tau_eta = Float64[],
    metric = Symbol[],
    mean = Vector{Float64}[],
    std  = Vector{Float64}[], # std across neurons
) 

for (i_c, c) in enumerate(c_array), (i_tau, tau_eta) in enumerate(tau_array)
    network_params = generate_ff_params_SRM0_tau(N, P, tau_eta, n_layers, c*external_input, α=30, J=1.4, g=g, seed=1)

    spiking_seed = join(["i_c_", lpad(string(i_c), 3, '0'), "_i_tau_", lpad(string(i_tau), 3, '0')])

    NMSE_total_r, NMSE_total_out_r, MSE_total_r, MSE_total_out_r, FRs, FRgr, normalisation_consts, normalisation_consts_out = run_spiking_vs_history_dependent_rate_online(network_params, seed=spiking_seed, show_progress=false)

    all_values = Dict(
                  :NMSE => [NMSE_total_r, NMSE_total_out_r],
                  :MSE => [MSE_total_r, MSE_total_out_r],
                  :RMSE => [sqrt.(MSE_total_r), sqrt.(MSE_total_out_r)],
                  :vars => [normalisation_consts, normalisation_consts_out],
                  :FR_s => [FRs],
                  :FR_gr => [FRgr])

    all_metrics = collect(keys(all_values))

    for (metric, values) in all_values
        if length(values) == 1
            μ, σ = get_stats(values[1])
            push!(results, (c, tau_eta, metric, μ, σ))
        elseif length(values) == 2
            μ, σ = get_stats(values[1], values[2])
            push!(results, (c, tau_eta, metric, μ, σ))
        else
            println("length: $(length(values))")
            println("size: $(size(values))")
            println(values)
            throw(ArgumentError("values of unknown size!"))
        end
    end
end

println("Simulations done. Saving...\n")

sim_path = "../simulations/scaling/"
# make folder if it does not exist yet
if !isdir(sim_path)
    mkdir(sim_path)
end

jldsave(sim_path * "scaling_summary.jld2",
                    summary_output=results,
                    g=g)

println("Done!")