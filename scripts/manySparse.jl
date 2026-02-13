import Random
using StatsBase: mean, std, var # for mean, var, ...
using DataFrames

using RenewalRate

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

function run_many_sparse(N::Int, P::Int, K::Int, n_layers::Int, n_samples::Int; g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, show_progress=false, POD_ID::Int=1)
    # n_samples is the number of different connectivities (and external inputs) that get sampled.

    # progress options: [:samples, :trials, :all] or none
    show_sample_progress = (show_progress == :samples)
    show_rate_progress = (show_progress ∈ [:trials, :all])
    show_spike_progress = (show_progress == :all)

    results = DataFrame(
        sample = Int[],
        trial = Int[],
        method = Symbol[],
        metric = Symbol[],
        mean = Vector{Float64}[],
        std  = Vector{Float64}[], # std across neurons
    )
    
    sample_progress = Progress(n_samples, showspeed=true, desc="Sample:", enabled=show_sample_progress)
    update!(sample_progress, force=true) # force show start of progress bar

    worker_string = join(["pod_", lpad(string(POD_ID), 3, '0'), "worker_", lpad(string(myid()), 3, '0')])
    for sample in 1:n_samples
        sample_string = join(["_sample_", lpad(string(sample), 3, '0')])
        sample_seed = join([worker_string, sample_string])
        trial_seed = join([sample_seed, "_trial_001"]) # to be consistent with orignal implementation (although this is ruined again by pods)

        @debug timestamp("Generating parameters for sample $sample...")

        external_input = generate_gaussian_input(P, g, seed=sample_seed)
        network_params = generate_ff_params_sparse(SRM0, N, P, K, n_layers, external_input, α=30, J=1.4, g=g, seed=sample_seed)

        h_gr, h_out_gr, rate_gr = run_history_dependent_rate(network_params, show_progress=show_rate_progress) # most computationally expensive model first
        h_s, h_out_s, did_spike = run_spiking(network_params, seed=trial_seed, show_progress=show_spike_progress)
        
        # compute performance and statistics
        MSE_total_gr = MSE(h_s, h_gr) # size (n_layers, N)
        MSE_total_out_gr = MSE(h_out_s, h_out_gr) # size (P,)
        normalisation_consts = var(h_s, dims=(1), corrected=false)[1, :, :] # size (n_layers, N)  # = denominator of NMSE (must be uncorrected!)
        normalisation_consts_out = var(h_out_s, dims=(1), corrected=false)[1, :] # size (P)

        all_values_by_method = Dict(
            :s => Dict(
                :vars => [normalisation_consts, normalisation_consts_out],
                :FR => [mean(did_spike, dims=(1))[1, :, :] ./ g.dt]
            ),
            :gr => Dict(
                :MSE => [MSE_total_gr, MSE_total_out_gr],
                :NMSE => [MSE_total_gr ./ normalisation_consts, MSE_total_out_gr ./ normalisation_consts_out],
                :RMSE => [sqrt.(MSE_total_gr), sqrt.(MSE_total_out_gr)], # NOTE: this is RMSE per neuron ≠ RMSE over population!
                :FR => [mean(rate_gr, dims=(1))[1, :, :]]
            )
        )

        # Compute stats per metric per method and save μ, σ per layer
        for (method, all_values) in all_values_by_method 
            for (metric, values) in all_values
                if length(values) == 1 # hidden layers stats
                    μ, σ = get_stats(values[1]) # each size (n_layers)
                    push!(results, (sample, 1, method, metric, μ, σ))
                elseif length(values) == 2 # [hidden, output (out)] stats
                    μ, σ = get_stats(values[1], values[2]) # each size (n_layers+1)
                    push!(results, (sample, 1, method, metric, μ, σ))
                else
                    println("length: $(length(values))")
                    println("size: $(size(values))")
                    println(values)
                    @warn timestamp("values of unknown size!")
                end
            end
        end
        
        next!(sample_progress) # update progress bar
        @debug timestamp("Sample $sample done!")
    end
    finish!(sample_progress)

    return results
end
