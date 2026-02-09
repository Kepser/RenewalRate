using Distributed

###################
# Global settings #
###################
N_SEEDS_PER_WORKER = 1
N_WORKERS = nworkers()

# Read command line arguments (if exists)
length(ARGS) >= 1 ? N_SEEDS_PER_WORKER = parse(Int, ARGS[1]) : nothing

println("Pod $(parse(Int, ENV["POD_INDEX"])): Initialising $N_WORKERS workers with $N_SEEDS_PER_WORKER seeds per worker")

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

    sim_path = "../simulations/LIF/"
    POD_ID = parse(Int, ENV["POD_INDEX"])

    function run_over_array_and_save(P_array::AbstractArray, N_array::AbstractArray,
                                     n_layers::Int, n_seeds::Int, g::global_parameters)
        length(P_array) == length(N_array) || throw(ArgumentError("P_array, N_array must be of the same length!"))
        n_P = length(P_array)
        workerid = myid()

        @debug timestamp("Running worker $workerid...")

        for i_P in 1:n_P
            P = P_array[i_P]
            N = N_array[i_P]

            @debug timestamp("Starting P=$P, N=$N for worker $workerid...")

            worker_output = run_many_LIF(N, P, n_layers, n_seeds, g=g, show_progress=false, POD_ID=POD_ID)

            jldsave(sim_path * "pod_$(POD_ID)_LIF_P$(P)_worker_$workerid.jld2",
                    worker_output=worker_output,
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
n_layers = 3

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
    run_over_array_and_save(P_array, N_array, n_layers, N_SEEDS_PER_WORKER, g)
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
                            NMSE_std_sample = Vector{Float64}[], # mean across neurons -> std. across samples
                            NMSE_std_all = Vector{Float64}[]) # std. across neurons, samples (effectively all pooled)

    for (i_P, P) in enumerate(P_array)
        N = N_array[i_P]

        @debug timestamp("Combining results for P=$P, N=$N..." )

        combined_output = DataFrame() # structure will be automatically inherited from workers
        for workerid in 2:N_WORKERS+1
            data = load(sim_path * "pod_$(POD_ID)_LIF_P$(P)_worker_$workerid.jld2")
            worker_output = data["worker_output"] # dataframe: sample | method | NMSE_mean | NMSE_std

            worker_output.sample .+= (workerid-2)*(N_SEEDS_PER_WORKER) # global sample id
            combined_output = vcat(combined_output, worker_output)

            # Technically, some summary statistics can already be calculated here and then smartly combined later
            # to save some overhead. However, this is kept to verify that entries are unique across samples and workers
        end

        @debug begin
            if allunique(combined_output.NMSE_mean)
                msg = timestamp("All workers with P=$P produced unique samples!")
            else
                msg = timestamp("Warning! Not all unique!")
            end
            msg
        end

        # if desired, save full pooled output here

        @debug timestamp("Writing output per method...")
        for method in unique(combined_output.method)
            subdf = combined_output[combined_output.method .== method, :] # length (n_samples,)

            NMSE_means = mean(subdf.NMSE_mean) # shape (n_layers+1,) as this is vector of vector
            NMSE_stds_sample = std(subdf.NMSE_mean)
            NMSE_stds_all = sqrt.(mean((x -> x .^ 2).(subdf.NMSE_std)) .+ var(subdf.NMSE_mean)) # using law of total variance; shape (n_layers+1,)

            # add to output dataframe
            push!(summary_output, (P, N, method, NMSE_means, NMSE_stds_sample, NMSE_stds_all))
        end
    end

    @info timestamp("Saving results...")

    # Save result
    jldsave(sim_path * "pod_$(POD_ID)_LIF_summary.jld2", summary_output=summary_output, g=g)

    @info timestamp("Done!")
end

combine_output_and_save(P_array, N_array, N_WORKERS, N_SEEDS_PER_WORKER, g)