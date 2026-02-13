using RenewalRate
import Random
using StatsBase: mean, std, var # for mean, var, ...
using DataFrames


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

function R2_stats(h_A, h_B)
    # Calculates R2 for all neurons across first dimension, and returns mean and
    # standard deviation of this along tail dimension.
    size(h_A) == size(h_B) || throw(ArgumentError("Both inputs must be of the same size!"))

    n_dims = length(size(h_A))
    (1 ≤ n_dims ≤ 3) || throw(ArgumentError("Input must be of dimensionality 2 or 3!"))
    if n_dims ≤ 2
        # no layers: size(h_A) = (n_steps+1, N)
        R2s = R2(h_A, h_B)
        return mean(R2s), std(R2s)
    elseif n_dims == 3
        # layered: size(h_A) = (n_steps+1, n_layers, N)
        R2s = R2(h_A, h_B) # shape (n_layers, N)
        return mean(R2s, dims=(2))[:, 1], std(R2s, dims=(2))[:, 1]
    end
end

function run_many_multistep(N::Int, P::Int, n_layers::Int, n_samples::Int, n_trials::Int; g::global_parameters=DEFAULT_GLOBAL_PARAMETERS, show_progress=false)
    # n_samples is the number of different connectivities (and external inputs) that get sampled.
    # For each sample, the spiking network is run n_trials times, both to get an accurate
    # measurement of the NMSE and R2 as well as to compare the rate networks to the mean spiking

    # progress options: [:samples, :trials, :all] or none
    show_sample_progress = (show_progress == :samples)
    show_rate_progress = (show_progress ∈ [:trials, :all])
    show_trial_progress = (show_progress == :trials)
    show_spike_progress = (show_progress == :all)

    results = DataFrame(sample = Int[],
                        trial = Int[],
                        method = Symbol[],
                        NMSE_mean = Vector{Float64}[],
                        NMSE_std = Vector{Float64}[])
    trial_averaged_results = DataFrame(sample = Int[],
                        NMSE_ms_mean = Vector{Float64}[], # vs gr
                        NMSE_ms_std = Vector{Float64}[],
                        NMSE_bound = Vector{Float64}[])

    sample_progress = Progress(n_samples, showspeed=true, desc="Sample:", enabled=show_sample_progress)
    update!(sample_progress, force=true) # force show start of progress bar

    worker_string = join(["worker_", lpad(string(myid()), 3, '0')])
    for sample in 1:n_samples
        sample_string = join(["_sample_", lpad(string(sample), 3, '0')])

        @debug timestamp("Generating parameters for sample $sample...")

        external_input = generate_multistep_input(P, g, onset_time=10.0, step_duration=50.0, seed=join([worker_string, sample_string]))
        network_params = generate_ff_params(SRM0, N, P, n_layers, external_input, α=10, J=1.08, g=g, seed=join([worker_string, sample_string]))
        
        @debug timestamp("Running rate models...")
        h_gr, h_out_gr, _, _ = run_history_dependent_rate(network_params, show_progress=show_rate_progress) # most computationally expensive model first
        h_cr, h_out_cr, _, _ = run_ordinary_rate(network_params, show_progress=show_rate_progress) # unoptimised, fully naive
        h_cro, h_out_cro, _, _ = run_ordinary_rate(network_params, show_progress=show_rate_progress, tau=7.0) # optimised
        h_ln, h_out_ln, _, _ = run_cascade_rate(network_params, show_progress=show_rate_progress, linearisation_fraction=1.6)
        
        all_methods_h = [h_cr, h_cro, h_ln, h_gr]
        all_methods_h_out = [h_out_cr, h_out_cro, h_out_ln, h_out_gr]
        all_method_symbols = [:cr, :cro, :ln, :gr]
        n_methods = length(all_methods_h)

        h_ms = zeros(size(h_gr)...) # size (n_steps+1, n_layers, N)
        # var_h_s = zeros(size(h_gr)...) # variance around h_ms
        h_out_ms = zeros(size(h_out_gr)...)
        # var_h_out_s = zeros(size(h_out_gr)...) # variance around h_out_ms

        # helper arrays for updating mean and var across trials
        h_hat = zeros(size(h_gr)...) # size (n_steps+1, n_layers, N) = weighted average of h_s
        w_hat = zeros(n_layers, N) # sum of weights
        M = zeros(n_layers, N) 

        h_out_hat = zeros(size(h_out_gr)...) # size (n_steps+1, P) = weighted average of h_out_s
        w_out_hat = zeros(P) # sum of weights
        M_out = zeros(P) 

        @debug timestamp("Running spiking trials...")

        trial_progress = Progress(n_trials, showspeed=true, desc="Spike trial:", enabled=show_trial_progress)
        update!(trial_progress, force=true) # force show start of progress bar
        for trial in 1:n_trials
            trial_string = join(["_trial_", lpad(string(trial), 3, '0')])
            h_s, h_out_s, _, _ = run_spiking(network_params, seed=join([worker_string, sample_string, trial_string]), show_progress=show_spike_progress)

            for i_method in 1:n_methods
                h_method = all_methods_h[i_method]
                h_out_method = all_methods_h_out[i_method]
                method = all_method_symbols[i_method]

                # compute performance
                μ, σ = NMSE_stats(h_s, h_method)
                μ_out, σ_out = NMSE_stats(h_out_s, h_out_method)
                NMSE_means = [μ..., μ_out]
                NMSE_stds = [σ..., σ_out]
                
                # store performance
                push!(results, (sample, trial, method, NMSE_means, NMSE_stds))
            end

            # online update of mean and variance across spiking realisations (Welford's algorithm)
            # delta1 = h_s .- h_ms
            # h_ms += delta1/trial
            # delta2 = h_s .- h_ms
            # var_h_s += delta1 .* delta2 # Actually, this is M_{2, trial} = var(:trial) * trial

            # delta1_out = h_out_s .- h_out_ms
            # h_out_ms += delta1_out/trial
            # delta2_out = h_out_s .- h_out_ms
            # var_h_out_s += delta1_out .* delta2_out # Actually, this is M_{2, trial}, = var(:trial) * trial

            # online update of mean and variance across spiking realisations (Welford's algorithm; custom weighted variation (see notes below))
            delta1 = h_s .- h_ms # shape (n_steps+1, n_layers, N)
            delta1_norm = delta1 / trial

            w = 1 ./ var(h_s, dims=(1), corrected=false)[1, :, :] # shape (n_layers, N,)
            w_hat .+= w
            h_hat .+= reshape(w, (1, n_layers, N)) .* h_s # neuron-wise multiplication

            M .+= w .* mean(delta1.^2, dims=(1))[1, :, :] .+ w_hat .* mean(2 * h_ms .* delta1_norm .+ delta1_norm.^2, dims=(1))[1, :, :] .- mean(2 * delta1_norm .* h_hat, dims=(1))[1, :, :]
            h_ms .+= delta1_norm
        
            # For output 
            delta1_out = h_out_s .- h_out_ms # shape (n_steps+1, P)
            delta1_out_norm = delta1_out / trial

            w_out = 1 ./ var(h_out_s, dims=(1), corrected=false)[1, :] # shape (P,)
            w_out_hat .+= w_out
            h_out_hat .+= reshape(w_out, (1, P)) .* h_out_s # neuron-wise multiplication

            M_out .+= w_out .* mean(delta1_out.^2, dims=(1))[1, :] .+ w_out_hat .* mean(2 * h_out_ms .* delta1_out_norm .+ delta1_out_norm.^2, dims=(1))[1, :] .- mean(2 * delta1_out_norm .* h_out_hat, dims=(1))[1, :]
            h_out_ms .+= delta1_out_norm
            
            next!(trial_progress)
        end
        finish!(trial_progress)

        NMSE_bound_s_per_neuron = M / n_trials # biased variance! (necessary as it is derived from mean(MSE(trial)) = mean(var(t)))
        NMSE_bound_out_s_per_neuron = M_out / n_trials

        μ, σ = NMSE_stats(h_ms, h_gr)
        μ_out, σ_out = NMSE_stats(h_out_ms, h_out_gr)
        NMSE_means = [μ..., μ_out]
        NMSE_stds = [σ..., σ_out]
        
        # NMSE_ms_s_per_neuron = mean(var_h_s, dims=(1))[1, :, :] ./ var(h_ms, dims=(1))[1, :, :] # shape (n_layers, N)
        # NMSE_ms_s[sample, 1:n_layers] = mean(NMSE_ms_s_per_neuron, dims=(2))[:, 1] # shape (n_layers,)
        # NMSE_ms_s_per_output = mean(var_h_out_s, dims=(1))[1, :] ./ var(h_out_ms, dims=(1))[1, :] # shape (P,)
        # NMSE_ms_s[sample, end] = mean(NMSE_ms_s_per_output) # scalar

        NMSE_bound = [mean(NMSE_bound_s_per_neuron, dims=(2))[:, 1]..., mean(NMSE_bound_out_s_per_neuron)]
        push!(trial_averaged_results, (sample, NMSE_means, NMSE_stds, NMSE_bound))

        next!(sample_progress) # update progress bar
        @debug timestamp("Sample $sample done!")
    end
    finish!(sample_progress)

    return results, trial_averaged_results
end
