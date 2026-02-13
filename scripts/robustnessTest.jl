using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using RenewalRate

import Random
using StatsBase: mean, std, var # for mean, var, ...
using DataFrames
using JLD2

# Enable debug messages
ENV["JULIA_DEBUG"] = Main
import Dates: format, now
timestamp(msg::String) = format(now(), "[dd u-HH:MM:SS]") * " " * msg

sim_path = "../simulations/robustnessTest/"

# make folder if it does not exist yet
if !isdir(sim_path)
    mkdir(sim_path)
end

function NMSE_stats(h_A, h_B)
    # Calculates NMSE for all neurons across first dimension, and returns mean and
    # standard deviation of this along tail dimension.
    size(h_A) == size(h_B) || throw(ArgumentError("Both inputs must be of the same size!"))

    n_dims = length(size(h_A))
    (1 ≤ n_dims ≤ 3) || throw(ArgumentError("Input must be of dimensionality 2 or 3!"))
    if n_dims ≤ 2
        # no layers: size(h_A) = (n_steps+1, N)
        NMSEs = NMSE(h_A, h_B)
        return mean(NMSEs), std(NMSEs) # shape (1,)
    elseif n_dims == 3
        # layered: size(h_A) = (n_steps+1, n_layers, N)
        NMSEs = NMSE(h_A, h_B) # shape (n_layers, N)
        return mean(NMSEs, dims=(2))[:, 1], std(NMSEs, dims=(2))[:, 1] # shape (n_layers,)
    end
end

function FR_stats(rate)
    # Calculates firing rate for all neurons across first dimension, and returns mean and
    # standard deviation of this along tail dimension.
    # rate input must be in kHz over time.

    n_dims = length(size(rate))
    (1 ≤ n_dims ≤ 3) || throw(ArgumentError("Input must be of dimensionality 2 or 3!"))
    if n_dims ≤ 2
        # no layers: size(did_spike) = (n_steps+1, N)
        FR_per_neuron = mean(rate, dims=(1))[1, :] # kHz
        return mean(FR_per_neuron), std(FR_per_neuron) # shape (1,)
    elseif n_dims == 3
        # layered: size(h_A) = (n_steps+1, n_layers, N)
        FR_per_neuron = mean(rate, dims=(1))[1, :, :] # kHz
        return mean(FR_per_neuron, dims=(2))[:, 1], std(FR_per_neuron, dims=(2))[:, 1] # shape (n_layers,)
    end
end

function main()
    # global settings
    P = 20
    N = 8000
    n_layers = 3

    dt_array = [0.1, 0.5, 1.0]
    T = 100.0
    delay = 1.0 # ms, should be at least max(dt) in simulation
    results = DataFrame(dt = Float64[],
                        NMSE_mean = Vector{Float64}[],
                        NMSE_std = Vector{Float64}[],
                        FR_mean_s = Vector{Float64}[],
                        FR_std_s = Vector{Float64}[],
                        FR_mean_gr = Vector{Float64}[],
                        FR_std_gr = Vector{Float64}[])

    for dt in dt_array
        g = global_parameters(
            dt = dt,
            T = T,
            delay = delay
        )

        @info timestamp("Generating parameters with dt=$dt")
        # With tau_eta = 20ms J needs to be increased to prevent loss of signal!
        external_input = generate_gaussian_input(P, g, seed=1)
        network_params = generate_ff_params(SRM0, N, P, n_layers, external_input, α=30, J=1.4, g=g, seed=1) # as input is already specified, neuron parameters and connectivity are the same for all dt

        @info timestamp("Running networks...")
        h_gr, h_out_gr, rate_gr, _ = run_history_dependent_rate(network_params, show_progress=true)
        h_s, h_out_s, did_spike, _ = run_spiking(network_params, seed=1, show_progress=true)

        @info timestamp("Done!\n")

        @info timestamp("Spikes per layer:\t Var:")
        for layer in 1:n_layers
            @info string(sum(did_spike[:, layer, :]), "\t\t", mean(var(h_s[:, layer, :], dims=(1))))
        end
        @info string("\t\t", mean(var(h_out_s, dims=(1))))

        μ, σ = NMSE_stats(h_s, h_gr)
        μ_out, σ_out = NMSE_stats(h_out_s, h_out_gr)
        NMSE_means = [μ..., μ_out]
        NMSE_stds = [σ..., σ_out]

        μ_s, σ_s = FR_stats(did_spike ./ g.dt) # compute mean and std of avg firing rate distribution 
        μ_gr, σ_gr = FR_stats(rate_gr)
        push!(results, (dt, NMSE_means, NMSE_stds, μ_s, σ_s, μ_gr, σ_gr))
    end

    @info timestamp("Saving results...")
    jldsave(sim_path * "gaussian_results.jld2", results=results)
    @info timestamp("Done!")
end

main()
