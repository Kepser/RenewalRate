using Distributed

###################
# Global settings #
###################
N_WORKERS = nworkers()
println("Initialising $N_WORKERS workers...")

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
    using StatsBase

    # Enable debug messages
    ENV["JULIA_DEBUG"] = Main
    import Dates: format, now
    timestamp(msg::String) = format(now(), "[dd u-HH:MM:SS]") * " " * msg

    sim_path = "../simulations/scaling/"
    POD_ID = parse(Int, ENV["POD_INDEX"])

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

    function run_and_save(N::Int, P::Int, n_layers::Int, c::Float64, tau_eta::Float64, external_input::AbstractArray{Float64}, g::global_parameters)
        # Different setup than usual:
        # Here all workers do DIFFERENT tasks, corresponding to different control parameters (--> N_WORKERS = n_tau*n_c is optimal)
        # Different connectivity samples are obtained through running multiple pods.

        output_file = sim_path * "pod_$(POD_ID)_scaling_c_$(c)_tau_$(tau_eta).jld2"
        if isfile(output_file)
            @debug timestamp("File $output_file already exists! Skipping...")
            return
        end

        workerid = myid()
        @debug timestamp("Running worker $workerid...")

        pod_seed = join(["pod_", lpad(string(POD_ID), 3, '0')])
        network_params = generate_ff_params_SRM0_tau(N, P, tau_eta, n_layers, c*external_input, α=30, J=1.4, g=g, seed=pod_seed)
        spiking_seed = join([pod_seed, "_i_c_", lpad(string(c), 3, '0'), "_i_tau_", lpad(string(tau_eta), 3, '0')])

        worker_output = DataFrame(
            c = Float64[],
            tau_eta = Float64[],
            method = Symbol[],
            metric = Symbol[],
            mean = Vector{Float64}[],
            std  = Vector{Float64}[], # std across neurons
        )

        MSE_total_r, MSE_total_out_r, FRs, FRgr, normalisation_consts, normalisation_consts_out = run_spiking_vs_history_dependent_rate_online(network_params, seed=spiking_seed, show_progress=false)

        all_values_by_method = Dict(
            :s => Dict(
                :vars => [normalisation_consts, normalisation_consts_out],
                :FR => [FRs]
            ),
            :gr => Dict(
                :MSE => [MSE_total_r, MSE_total_out_r],
                :NMSE => [MSE_total_r ./ normalisation_consts, MSE_total_out_r ./ normalisation_consts_out],
                :RMSE => [sqrt.(MSE_total_r), sqrt.(MSE_total_out_r)], # NOTE: this is RMSE per neuron ≠ RMSE over population!
                :FR => [FRgr]
            )
        )

        # Compute stats per metric per method and save μ, σ per layer
        for (method, all_values) in all_values_by_method 
            for (metric, values) in all_values
                if length(values) == 1 # hidden layers stats
                    μ, σ = get_stats(values[1]) # each size (n_layers)
                    push!(worker_output, (c, tau_eta, method, metric, μ, σ))
                elseif length(values) == 2 # [hidden, output (out)] stats
                    μ, σ = get_stats(values[1], values[2]) # each size (n_layers+1)
                    push!(worker_output, (c, tau_eta, method, metric, μ, σ))
                else
                    println("length: $(length(values))")
                    println("size: $(size(values))")
                    println(values)
                    @warn timestamp("values of unknown size!")
                end
            end
        end
        
        jldsave(output_file,
                worker_output=worker_output,
                g=g)
        return
    end
end

# Set up parameters in master process

# make folder if it does not exist yet
if !isdir(sim_path)
    mkdir(sim_path)
end

P = 20
N = 8000
n_layers = 3

g = global_parameters(
    dt = 1.0,   # ms
    T = 10000.0,  # ms
    delay = 1.0 # ms, should be at least max(dt) in simulation
)
t_array = g.dt*range(0, g.n_steps)

println("Generating external input...")
external_input = generate_gaussian_input(P, g, seed=1)


c_array = [0.0, 0.5, 1.0, 1.5, 2.0]
tau_array = [10.0, 20.0, 40.0]
n_c = length(c_array)
n_tau = length(tau_array)

############################
# Run code for all workers #
############################

@info timestamp("Starting $N_WORKERS workers to perform $(n_c*n_tau) simulations...")
@sync @distributed for (c, tau_eta) in collect(Iterators.product(c_array, tau_array))
    run_and_save(N, P, n_layers, c, tau_eta, external_input, g)
end

@info timestamp("Done! Now merging results...")

function merge_results_and_save(c_array::AbstractArray, tau_array::AbstractArray, g::global_parameters)
    # As each worker does independent work, no real merging is necessary, only concatenation
    pooled_df = DataFrame()
    for c in c_array, tau_eta in tau_array
        data = load(sim_path * "pod_$(POD_ID)_scaling_c_$(c)_tau_$(tau_eta).jld2")
        results = data["worker_output"] # DataFrame; c | tau_eta | method | metric | mean | std
        pooled_df = vcat(pooled_df, results)
    end

    jldsave(sim_path * "pod_$(POD_ID)_scaling_summary.jld2",
                    summary_output=pooled_df,
                    g=g)
end

merge_results_and_save(c_array, tau_array, g)

@info timestamp("Done!")