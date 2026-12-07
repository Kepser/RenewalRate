using RenewalRate
using RenewalRate: DEFAULT_GAUSSIAN_SRM0, ff_params
using JLD2
using DataFrames
using StatsBase # for mean, var, ...
import Random # to set the random seed
using FFTW

sim_path = "../simulations/spectrum/"
mkpath(sim_path) # make folder if it does not exist yet


function getfreqs(steps::Int, dt::Number)
    # Return frequencies in units of 1e3/[dt]
    # if [dt] = ms, then [f] = Hz
    return rfftfreq(steps, 1000/dt)
end
function getfreqs(g::global_parameters)
    return getfreqs(g.n_steps+1, g.dt)
end
function PSD(y::Array{Float64}, dt::Number, args...; kwargs...)
    # perform FFT and compute power spectrum
    y_hat = rfft(y, args...; kwargs...) .* dt # y_hat is unitless and unnormalized
    T = size(y, 1)*dt
    return (1/T) .* abs2.(y_hat) # Power in units of [y]^2 * [t]
    # if [y] = mV,  then [PSD/1000] = mV^2/Hz
    # if [y] = kHz, then [1000*PSD] = Hz
end

struct rateOutput
    h::Array{Float64, 3}
    h_out::Array{Float64, 2}
    rate::Array{Float64, 3}
end
struct spikeOutput
    h::Array{Float64, 3}
    h_out::Array{Float64, 2}
end

n_reps = 50

P = 20
N = 8000
n_layers = 3

g = global_parameters(
    dt = 0.1,   # ms
    T = 1000.0,  # ms
    delay = 1.0 # ms, should be at least max(dt) in simulation
)

freqs = getfreqs(g)
n_freqs = length(freqs)

df = DataFrame(
    method = Symbol[],
    type = Symbol[], # :potential or :rate
    rep = Int[],
    data = Array{Float64, 2}[] # size (n_freqs, n_layers) or (n_freqs, n_layers+1)
)

np_base = generate_ff_params(SRM0, N, P, n_layers, Array{Float64}(undef, g.n_steps+1, P), g=g, seed="params"; DEFAULT_GAUSSIAN_SRM0.α, DEFAULT_GAUSSIAN_SRM0.J)

for rep in 1:n_reps
    input_seed = "input_$rep"
    external_input = generate_gaussian_input(P, g, seed=input_seed)
    network_params = ff_params{SRM0}(np_base.F, np_base.G, np_base.J, DEFAULT_GAUSSIAN_SRM0.α * copy(external_input), np_base.hidden_parameters, np_base.out_parameters, np_base.g)

    h_or, h_out_or, rate_or, _ = run_ordinary_rate(network_params, show_progress=false)
    h_hdr, h_out_hdr, rate_hdr, _ = run_history_dependent_rate(network_params, show_progress=false)
    h_s, h_out_s, _, _ = run_spiking(network_params, seed="spiking_$rep", show_progress=false)

    all_output = Dict(
        :hdr => rateOutput(h_hdr, h_out_hdr, rate_hdr),
        :or => rateOutput(h_or, h_out_or, rate_or),
        :s => spikeOutput(h_s, h_out_s)
    )
    for (method, output) in all_output
        # get spectrum over time dimension (1)
        if isa(output, rateOutput)
            rate_PSD = PSD(output.rate, g.dt, 1) # size (n_freqs, n_layers, N) 
            push!(df, (method, :rate, rep, mean(rate_PSD, dims=(3))[:, :, 1]))
        end
        h_PSD = PSD(output.h, g.dt, 1) # size (n_freqs, n_layers, N)
        h_out_PSD = PSD(output.h_out, g.dt, 1) # size (n_freqs, P)
        means = Array{Float64}(undef, n_freqs, n_layers+1)
        
        means[:, 1:n_layers] = mean(h_PSD, dims=(3))[:, :, 1]
        means[:, end] = mean(h_out_PSD, dims=(2))[:, 1]
        push!(df, (method, :potential, rep, means))
    end
end 

jldsave(sim_path * "PSD_gaussian_SRM0_dt_0_1.jld2", results=df, freqs=freqs, g=g)