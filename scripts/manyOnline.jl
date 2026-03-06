using RenewalRate
using RenewalRate: AbstractParameters
import Random
using StatsBase: mean, std, var # for mean, var, ...
using DataFrames
using ProgressMeter


########################
# ONLINE CANNOT BE USED FOR MULTIPLE TRIALS, ONLY MULTIPLE SAMPLES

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

function run_many_online(T::Type{<:AbstractParameters}, input_generator::Function, N::Int, P::Int, n_layers::Int, n_samples::Int, g::global_parameters, α::Number, J::Number, global_kernel::AbstractVector; show_progress=false, POD_ID::Int=1)
    # Run network for three rate models (HDR, ordinary, global kernel) and compare to spiking of type T (i.e. SRM0 or LIF/LIF_discrete).
    # n_samples is the number of different connectivities (and external inputs) that get sampled.

    # progress options: [:samples, :trials, :all] or none
    show_sample_progress = (show_progress == :samples)
    show_rate_progress = (show_progress ∈ [:trials, :all])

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

        external_input = input_generator(P, g, seed=sample_seed)
        network_params = generate_ff_params(T, N, P, n_layers, external_input, α=α, J=J, g=g, seed=sample_seed)
        
        MSE_total_hdr, MSE_total_out_hdr, MSE_total_ln, MSE_total_out_ln, FRs, FRhdr, FRln, var_h_s, var_h_out_s = run_spiking_vs_history_dependent_rate_vs_cascade_online(network_params, global_kernel, seed=trial_seed, show_progress=show_rate_progress)
        
        all_values_by_method = Dict(
            :s => Dict(
                :vars => [var_h_s, var_h_out_s],
                :FR => [FRs]
            ),
            :hdr => Dict(
                :MSE => [MSE_total_hdr, MSE_total_out_hdr],
                :NMSE => [MSE_total_hdr ./ var_h_s, MSE_total_out_hdr ./ var_h_out_s],
                :RMSE_single => [sqrt.(MSE_total_hdr), sqrt.(MSE_total_out_hdr)], # NOTE: this is RMSE per neuron ≠ RMSE over population!
                :FR => [FRhdr]
            ),
            :ln => Dict(
                :MSE => [MSE_total_ln, MSE_total_out_ln],
                :NMSE => [MSE_total_ln ./ var_h_s, MSE_total_out_ln ./ var_h_out_s],
                :RMSE_single => [sqrt.(MSE_total_ln), sqrt.(MSE_total_out_ln)], # NOTE: this is RMSE per neuron ≠ RMSE over population!
                :FR => [FRln]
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

                    if metric == :MSE # If MSE exists, calculate population RMSE per layer (zero variance by definition)
                        push!(results, (sample, 1, method, :RMSE, sqrt.(μ), zero(μ)))
                    end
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
