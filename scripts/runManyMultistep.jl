using Distributed

###################
# Global settings #
###################
N_SEEDS_PER_WORKER = 1
N_TRIALS_PER_SEED = 1
N_WORKERS = nworkers()

# Read command line arguments (if exists)
length(ARGS) >= 1 ? N_SEEDS_PER_WORKER = parse(Int, ARGS[1]) : nothing
length(ARGS) >= 2 ? N_TRIALS_PER_SEED = parse(Int, ARGS[2]) : nothing

println("Initialising $N_WORKERS workers with $N_SEEDS_PER_WORKER seeds per worker, $N_TRIALS_PER_SEED trials per seed")

##########################
# Initialise all workers #
##########################

# Activate environment for all workers
@everywhere begin
    using Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()
end

# Package imports and function definitions for all workers
@everywhere begin
    using RenewalRate
    using JLD2
    using DataFrames

    # Enable debug messages
    ENV["JULIA_DEBUG"] = Main
    import Dates: format, now
    timestamp(msg::String) = format(now(), "[dd u-HH:MM:SS]") * " " * msg

    sim_path = "../simulations/multistep/"

    function run_over_array_and_save(P_array::AbstractArray, N_array::AbstractArray, n_trials_array::AbstractArray,
                                     n_layers::Int, n_seeds::Int, g::global_parameters)
        ((length(P_array) == length(N_array)) && (length(P_array) == length(n_trials_array))) || throw(ArgumentError("P_array, N_array and n_trials_array must all be of the same length!"))
        n_P = length(P_array)
        workerid = myid()

        @debug timestamp("Running worker $workerid...")

        for i_P in 1:n_P
            P = P_array[i_P]
            N = N_array[i_P]
            n_trials = n_trials_array[i_P]

            @debug timestamp("Starting P=$P, N=$N for worker $workerid...")

            worker_output, trial_averaged_output = run_many_multistep(N, P, n_layers, n_seeds, n_trials, g=g, show_progress=false)

            jldsave(sim_path * "multistep_P$P" * "_worker_$workerid.jld2",
                    worker_output=worker_output,
                    trial_averaged_output=trial_averaged_output,
                    g=g)
        end
    end
end

# Set up parameters in master process

# make folder if it does not exist yet
if !isdir(sim_path)
    mkdir(sim_path)
end

# Each worker runs the same simulations (same P_array, N_array, etc.) but with different seeds
# P_array = [5, 10, 20, 40, 60, 80]
P_array = [80, 60, 40, 20, 10, 5] # start with largest to test if system can handle it
N_array = P_array.^3
n_trials_array = fill(N_TRIALS_PER_SEED, size(P_array))
n_layers = 1

n_P = length(P_array)

g = global_parameters(
    dt = 1.0,   # ms
    T = 1000.0,  # ms
    delay = 1.0 # ms, should be at least max(dt) in simulation
)

############################
# Run code for all workers #
############################

@info timestamp("Starting workers...")
@sync @distributed for i_worker in 1:N_WORKERS
    run_over_array_and_save(P_array, N_array, n_trials_array, n_layers, N_SEEDS_PER_WORKER, g)
end

#####################################
# Combine outputs into one new file #
#####################################
function combine_output_and_save(P_array, N_array, N_WORKERS, N_SEEDS_PER_WORKER, g)
    @info timestamp("Combining results...")

    summary_output = DataFrame(P = Int[],
                            N = Int[],
                            method = Symbol[],
                            NMSE_mean = Vector{Float64}[],
                            NMSE_std_sample = Vector{Float64}[], # mean across neurons -> std. across (pooled) samples and trials 
                            NMSE_std_all = Vector{Float64}[]) # std. across neurons, samples and trials (effectively all pooled)
    bound_output = DataFrame(P = Int[],
                            N = Int[],
                            NMSE_bound = Vector{Float64}[])

    for (i_P, P) in enumerate(P_array)
        N = N_array[i_P]

        @debug timestamp("Combining results for P=$P, N=$N..." )

        combined_output = DataFrame() # structure will be automatically inherited from workers
        combined_trial_averaged_output = DataFrame()
        for workerid in 2:N_WORKERS+1
            data = load(sim_path * "multistep_P$P" * "_worker_$workerid.jld2")
            worker_output = data["worker_output"] # dataframe: sample | trial | method | NMSE_mean | NMSE_std
            trial_averaged_output = data["trial_averaged_output"] # dataframe: sample | NMSE_ms_mean | NMSE_ms_std | NMSE_bound

            worker_output.sample .+= (workerid-2)*(N_SEEDS_PER_WORKER) # global sample id
            trial_averaged_output.sample .+= (workerid-2)*(N_SEEDS_PER_WORKER) # global sample id
            
            combined_output = vcat(combined_output, worker_output)
            combined_trial_averaged_output = vcat(combined_trial_averaged_output, trial_averaged_output)

            # Technically, some summary statistics can already be calculated here and then smartly combined later
            # to save some overhead. However, this is kept to verify that all trials are unique across samples and workers
        end

        @debug begin
            if allunique(combined_output.NMSE_mean)
                msg = timestamp("All workers with P=$P produced unique samples and trials!")
            else
                msg = timestamp("Warning! Not all unique!")
            end
            msg
        end

        # if desired, save full pooled output here

        @debug timestamp("Writing output per method...")
        for method in unique(combined_output.method)
            subdf = combined_output[combined_output.method .== method, :] # pooled samples and trials; length (n_samples * n_trials)

            # # Average across trials; gives dataframe: sample | method | NMSE_mean | NMSE_std
            # trial_averaged_method_output = combine(groupby(subdf, [:sample, :method]), [:NMSE_mean, :NMSE_std] .=> x -> [mean(x)], renamecols=false)
            # trial_std_method_output = combine(groupby(subdf, [:sample, :method]), :NMSE_mean => x -> [std(x)], renamecols=false)

            NMSE_means = mean(subdf.NMSE_mean) # shape (n_layers+1,) as this is vector of vector
            NMSE_stds_sample = std(subdf.NMSE_mean)
            NMSE_stds_all = sqrt.(mean((x -> x .^ 2).(subdf.NMSE_std)) .+ var(subdf.NMSE_mean))  # using law of total variance

            # add to output dataframe
            push!(summary_output, (P, N, method, NMSE_means, NMSE_stds_sample, NMSE_stds_all))
        end

        # also add ms_gr method (no trials)
        NMSE_means = mean(combined_trial_averaged_output.NMSE_ms_mean) # shape (n_layers+1,) as this is vector of vector
        NMSE_stds_sample = std(combined_trial_averaged_output.NMSE_ms_mean)
        NMSE_stds_all = sqrt.(mean((x -> x .^ 2).(combined_trial_averaged_output.NMSE_ms_std)) .+ var(combined_trial_averaged_output.NMSE_ms_mean)) # using law of total variance
        # note: lambda function (x -> λ.(x)).() is used to broadcast over vector of vector 

        # add to output dataframe
        push!(summary_output, (P, N, :gr_ms, NMSE_means, NMSE_stds_sample, NMSE_stds_all))
        NMSE_bounds = mean(combined_trial_averaged_output.NMSE_bound) # average across samples; shape (n_layers+1,)
        push!(bound_output, (P, N, NMSE_bounds))
    end

    @info timestamp("Saving results...")

    # Save result
    jldsave(sim_path * "multistep_summary.jld2", summary_output=summary_output, bound_output=bound_output, g=g)

    @info timestamp("Done!")
    return summary_output, bound_output
end

combine_output_and_save(P_array, N_array, N_WORKERS, N_SEEDS_PER_WORKER, g)