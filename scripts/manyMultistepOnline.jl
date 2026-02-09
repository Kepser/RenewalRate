import Random
using StatsBase: mean, std, var # for mean, var, ...
using DataFrames

using RenewalRate

########################
# ONLINE CANNOT BE USED FOR MULTIPLE TRIALS, ONLY MULTIPLE SAMPLES

function run_many_multistep(N::Int, P::Int, n_layers::Int, n_samples::Int; g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, show_progress=false)
    # n_samples is the number of different connectivities (and external inputs) that get sampled.
    # For each sample, the spiking network is run n_trials times, both to get an accurate
    # measurement of the NMSE and R2 as well as to compare the rate networks to the mean spiking

    # progress options: [:samples, :trials, :all] or none
    show_sample_progress = (show_progress == :samples)
    show_rate_progress = (show_progress ∈ [:trials, :all])

    results = DataFrame(sample = Int[],
                        trial = Int[],
                        method = Symbol[],
                        NMSE_mean = Vector{Float64}[],
                        NMSE_std = Vector{Float64}[])

    sample_progress = Progress(n_samples, showspeed=true, desc="Sample:", enabled=show_sample_progress)
    update!(sample_progress, force=true) # force show start of progress bar

    all_method_symbols = [:gr, :cr, :cro]
    n_methods = length(all_method_symbols)

    worker_string = join(["worker_", lpad(string(myid()), 3, '0')])
    for sample in 1:n_samples
        sample_string = join(["_sample_", lpad(string(sample), 3, '0')])
        sample_seed = join([worker_string, sample_string])
        trial_seed = join([sample_seed, "_trial_001"]) # to be consistent with orignal implementation

        @debug timestamp("Generating parameters for sample $sample...")

        external_input = generate_multistep_input(P, g, onset_time=10.0, step_duration=50.0, seed=sample_seed)
        network_params = generate_ff_params_SRM0(N, P, n_layers, external_input, α=10, J=1.08, g=g, seed=sample_seed)
        
        NMSE_all_gr, NMSE_all_out_gr, NMSE_all_cr, NMSE_all_out_cr, NMSE_all_cro, NMSE_all_out_cro = run_spiking_vs_history_dependent_rate_vs_ordinary_rate_online(network_params, seed=trial_seed, show_progress=show_rate_progress, tau=7.0)

        # Calculate stats:
        all_method_NMSE = [NMSE_all_gr, NMSE_all_cr, NMSE_all_cro]
        all_method_out_NMSE = [NMSE_all_out_gr, NMSE_all_out_cr, NMSE_all_out_cro]
        for i_method in 1:n_methods
            NMSEs = all_method_NMSE[i_method]
            NMSEs_out = all_method_out_NMSE[i_method]
            method = all_method_symbols[i_method]

            # compute performance
            μ, σ = mean(NMSEs, dims=(2))[:, 1], std(NMSEs, dims=(2))[:, 1] # shape (n_layers,)
            μ_out, σ_out = mean(NMSEs_out), std(NMSEs_out) # scalars
            NMSE_means = [μ..., μ_out]
            NMSE_stds = [σ..., σ_out]
            
            # store performance
            push!(results, (sample, 1, method, NMSE_means, NMSE_stds))
        end

        next!(sample_progress) # update progress bar
        @debug timestamp("Sample $sample done!")
    end
    finish!(sample_progress)

    return results
end
