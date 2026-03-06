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

struct rateOutput
    h::Array{Float64, 3}
    h_out::Array{Float64, 2}
    rate::Array{Float64, 3}
end

function process_stats!(df::DataFrame, method_stats::Dict, method::Symbol, sample::Int)
    for (metric, values) in method_stats
        if length(values) == 1 # hidden layers stats
            μ, σ = get_stats(values[1]) # each size (n_layers)
            push!(df, (sample, 1, method, metric, μ, σ))
        elseif length(values) == 2 # [hidden, output (out)] stats
            μ, σ = get_stats(values[1], values[2]) # each size (n_layers+1)
            push!(df, (sample, 1, method, metric, μ, σ))

            if metric == :MSE # If MSE exists, calculate population RMSE per layer (zero variance by definition)
                push!(df, (sample, 1, method, :RMSE, sqrt.(μ), zero(μ)))
            end
        else
            println("length: $(length(values))")
            println("size: $(size(values))")
            println(values)
            @warn timestamp("values of unknown size!")
        end
    end
end

function run_many_all(T::Type{<:AbstractParameters}, input_generator::Function, N::Int, P::Int, n_layers::Int, n_samples::Int, g::global_parameters, α::Number, J::Number, global_kernel::AbstractVector, linearisation_fraction::Number; show_progress=false, POD_ID::Int=1)
    # Run network for all rate models and compare to spiking of type T (i.e. SRM0 or LIF/LIF_discrete).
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

    kernel_duration = length(global_kernel)*g.dt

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
        
        # Included methods:
        # :s    Spiking
        # :hdr  HDR
        # :or   ordinary
        # :op   optimised kernel per neuron
        # :opg  optimised global kernel
        # :lr   linear response per neuron

        h_hdr, h_out_hdr, rate_hdr, _ = run_history_dependent_rate(network_params, show_progress=show_rate_progress)
        h_op, h_out_op, rate_op, _ = fit_and_run_optimized_rate(network_params, is_global=false, kernel_duration=kernel_duration, seed_train=join([trial_seed, "_train"]), show_progress=show_rate_progress)
        h_opg, h_out_opg, rate_opg, _ = run_cascade_rate(network_params, global_kernel, show_progress=show_rate_progress)
        h_lr, h_out_lr, rate_lr, _ = run_cascade_rate(network_params, linearisation_fraction=linearisation_fraction, kernel_duration=kernel_duration, show_progress=show_rate_progress)
        h_or, h_out_or, rate_or, _ = run_ordinary_rate(network_params, show_progress=show_rate_progress)
        h_s, h_out_s, did_spike, _ = run_spiking(network_params, seed=trial_seed, show_progress=show_rate_progress)

        all_rate_output = Dict(
            :hdr => rateOutput(h_hdr, h_out_hdr, rate_hdr),
            :op => rateOutput(h_op, h_out_op, rate_op),
            :opg => rateOutput(h_opg, h_out_opg, rate_opg),
            :lr => rateOutput(h_lr, h_out_lr, rate_lr),
            :or => rateOutput(h_or, h_out_or, rate_or),
        )

        var_h_s = var(h_s, dims=(1), corrected=false)[1, :, :]
        var_h_out_s = var(h_out_s, dims=(1), corrected=false)[1, :]

        # Compute stats per method and save μ, σ per layer
        for (method, output) in all_rate_output
            MSEs = [MSE(h_s, output.h), MSE(h_out_s, output.h_out)]

            method_stats = Dict(
                :MSE => MSEs, 
                :NMSE => [MSEs[1] ./ var_h_s, MSEs[2] ./ var_h_out_s],
                :RMSE_single => [sqrt.(MSEs[1]), sqrt.(MSEs[2])],
                :FR => [mean(output.rate, dims=(1))[1, :, :]]
            )

            process_stats!(results, method_stats, method, sample)
        end
        # also save spiking stats
        s_stats = Dict(
            :var => [var_h_s, var_h_out_s],
            :FR => [mean(did_spike, dims=(1))[1, :, :] ./ g.dt]
        )
        process_stats!(results, s_stats, :s, sample)

        next!(sample_progress) # update progress bar
        @debug timestamp("Sample $sample done!")
    end
    finish!(sample_progress)

    return results
end
