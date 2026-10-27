# Run spiking, per-neuron optimised and global optimised for varying network sizes (but not too big)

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

# Package imports and function definitions for all workers
@everywhere begin
    using RenewalRate
    using RenewalRate: DEFAULT_GAUSSIAN_SRM0
    using JLD2
    using DataFrames

    include("./cascadeComparison.jl")

    # Enable debug messages
    ENV["JULIA_DEBUG"] = Main
    import Dates: format, now
    timestamp(msg::String) = format(now(), "[dd u-HH:MM:SS]") * " " * msg

    sim_path = "../simulations/cascade_SRM0_scaling/"
    kernel_file = "../simulations/global_kernel/trained_global_kernel.jld2"
    POD_ID = parse(Int, ENV["POD_INDEX"])

    function run_over_array_and_save(PN_array::AbstractArray,
                                     n_layers::Int, n_seeds::Int, g::global_parameters)
        n_sims = length(PN_array)
        workerid = myid()

        @debug timestamp("Running worker $workerid...")
        
        global_kernel = load(kernel_file)["global_kernel"]

        for i_sim in 1:n_sims
            P = PN_array[i_sim].P
            N = PN_array[i_sim].N

            output_path = sim_path * "pod_$(POD_ID)_gaussian_cascade_SRM0_P$(P)_worker_$workerid.jld2"
            if isfile(output_path) # Check if this simulation was already done
                @debug timestamp("File $output_path already exists! Skipping...")
                continue
            end

            @debug timestamp("Starting P=$P, N=$N for worker $workerid...")

            worker_output = runCascadeComparison(SRM0, generate_gaussian_input, N, P, n_layers, n_seeds, g, DEFAULT_GAUSSIAN_SRM0.α, DEFAULT_GAUSSIAN_SRM0.J, global_kernel, show_progress=false, POD_ID=POD_ID)
                
            jldsave(output_path,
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

# Each worker runs all simulations (same PN_array, etc.) but with different seeds
PN_array = [
    (P=40, N= 64000), # start with largest to test if system can handle it
    (P=20, N=  8000),
    (P=10, N=  1000),
    (P= 5, N=   125)
] # following N = P^3
n_layers = 3

g = global_parameters(
    dt = 1.0,   # ms
    T = 10000.0,  # ms
    delay = 1.0 # ms, should be at least max(dt) in simulation
)

############################
# Run code for all workers #
############################

@info timestamp("Starting workers...")
@sync @distributed for i_worker in 1:N_WORKERS
    run_over_array_and_save(PN_array, n_layers, N_SEEDS_PER_WORKER, g)
end

#####################################
# Combine outputs into one new file #
#####################################
function combine_output_and_save(PN_array, N_WORKERS, N_SEEDS_PER_WORKER, g)
    @info timestamp("Combining results...")

    summary_output = DataFrame(
        P = Int[],
        N = Int[],
        method = Symbol[],
        metric = Symbol[],
        mean = Vector{Float64}[],
        std_sample = Vector{Float64}[], # mean across neurons -> std. across samples
        std_all = Vector{Float64}[] # std. across neurons, samples (effectively all pooled)
    )

    n_sims = length(PN_array)
    for i_sim in 1:n_sims
        P = PN_array[i_sim].P
        N = PN_array[i_sim].N

        @debug timestamp("Combining results for P=$P, N=$N..." )

        combined_output = DataFrame() # structure will be automatically inherited from workers
        for workerid in 2:N_WORKERS+1
            data = load(sim_path * "pod_$(POD_ID)_gaussian_cascade_SRM0_P$(P)_worker_$workerid.jld2")
            worker_output = data["worker_output"] # dataframe: sample | method | metric | mean | std

            worker_output.sample .+= (workerid-2)*(N_SEEDS_PER_WORKER) # global sample id
            combined_output = vcat(combined_output, worker_output)

            # Technically, some summary statistics can already be calculated here and then smartly combined later
            # to save some overhead. However, this is kept to verify that entries are unique across samples and workers
        end

        @debug begin
            if allunique(combined_output.mean)
                msg = timestamp("All workers with P=$P,N=$N produced unique samples!")
            else
                msg = timestamp("Warning! Not all unique!")
            end
            msg
        end

        # if desired, save full pooled output here

        @debug timestamp("Writing output per method...")
        for method in unique(combined_output.method), metric in unique(combined_output.metric)
            subdf = combined_output[(combined_output.method .== method) .&& (combined_output.metric .== metric), :] # length (n_samples,)

            size(subdf, 1) == 0 && continue # Not all method-metric combinations exists; empty ones are skipped

            mean_per_layer = mean(subdf.mean) # shape (n_layers+1,) or (n_layers,)  # no need to specify dims as subdf.mean is vector of vector
            std_per_layer_sample = std(subdf.mean) # same shape
            std_per_layer_all = sqrt.(mean((x -> x .^ 2).(subdf.std)) .+ var(subdf.mean)) # same shape  # using law of total variance

            # add to output dataframe
            push!(summary_output, (P, N, method, metric, mean_per_layer, std_per_layer_sample, std_per_layer_all))
        end
    end

    @info timestamp("Saving results...")

    # Save result
    jldsave(sim_path * "pod_$(POD_ID)_gaussian_cascade_SRM0_summary.jld2", summary_output=summary_output, g=g)

    @info timestamp("Done!")
end

combine_output_and_save(PN_array, N_WORKERS, N_SEEDS_PER_WORKER, g)