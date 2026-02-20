module RenewalRate

using ProgressMeter
using StatsBase # for mean, var, ...
using LinearAlgebra: mul!
import Random # to set the random seed and shuffle arrays
using Interpolations: linear_interpolation, Flat # for approximating gain function
using Distributions: Normal, Truncated # for sampling parameters from truncated normal dists
using UnPack # For easy unpacking of structs
import FFTW: ifft # for spectrum-based input
using OnlineStats # For performance measure of online networks

export
    ## core utils
    global_parameters, 
    DEFAULT_GLOBAL_PARAMETERS,
    DEFAULT_H_RANGE,
    generate_patterns,
    generate_connectivity,
    lambda_to_kappa,
    # shift_first_dimension!,
    MSE,
    NMSE,
    R2,

    ## external input
    generate_gaussian_input,
    generate_step_input,
    generate_1D_step_input,
    generate_multistep_input,
    generate_intermediate_step_to_gaussian_input,
    generate_multistep_to_gaussian_input,
    generate_1D_step_to_gaussian_input,
    generate_fourier_input,

    ## Neuron functions
    SRM0,
    SRM0_parameters,
    LIF,
    LIF_parameters,
    LIF_discrete,
    LIF_parameters_discrete,
    DEFAULT_SRM0_PARAMETERS,
    DEFAULT_LIF_PARAMETERS,
    DEFAULT_LIF_PARAMETERS_DISCRETE,
    # eta,
    # f,
    # f!,
    # gain,
    # generate_last_spikes,
    # initialise_Q,
    # update_potential,
    # estimate_linear_response,

    ## Single neuron simulations
    sn_params,
    run_single_spiking,     # input potential + refractory kernel implementation
    run_single_spiking_alt, # LIF only: conventional LIF reset implementation
    run_single_history_dependent_rate,
    run_single_ordinary_rate,
    run_single_cascade_rate,
    # estimate_linear_response_h,
    run_single_cascade_rate,

    ## Standard multilayer networks
    ff_params,
    generate_ff_params,
    run_spiking,
    run_spiking_alt,         # LIF only: conventional LIF reset implementation
    run_history_dependent_rate,
    run_ordinary_rate,
    run_ordinary_rate_cascade,
    run_cascade_rate,

    ## Sparse multilayer networks
    ff_params_sparse,
    generate_ff_params_sparse,

    ## Online multilayer networks
    # generate_ff_params_tau,
    # run_spiking_vs_history_dependent_rate_online,
    # run_spiking_vs_history_dependent_rate_vs_ordinary_rate_online,
    # run_spiking_vs_history_dependent_rate_vs_ordinary_rate_vs_lnc_online,

    ## Kernel fitting
    fit_linear_kernels,
    fit_optimized_rate,
    fit_and_run_optimized_rate
    # calculate_target_potential,
    # exp_base,
    # constrained_ls,
    # compose_Xy4ls,
######

# Core functions
include("functions.jl")
include("functionsSRM0.jl")
include("functionsLIF.jl")
include("input.jl")

# Single neuron (homogeneous network)
include("singleNeuronSimulations.jl")
include("singleNeuronSimulationsSRM0.jl")
include("singleNeuronSimulationsLIF.jl")

# Multilayer feedforward networks
include("multilayerNetworks.jl")
include("multilayerNetworksSRM0.jl")
# include("multilayerNetworksSRM0Online.jl")
include("multilayerNetworksSRM0Sparse.jl")

# LIF
include("multilayerNetworksLIF.jl")
# include("multilayerNetworksLIFOnline.jl")

# Kernel fitting
include("kernelFitting.jl")

end