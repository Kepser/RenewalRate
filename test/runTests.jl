using RenewalRate
using StatsBase: mean
using Test

# Structure:
# - Input generation
# - Homogeneous networks
#   - SRM0
#   - LIF
# - Multilayer networks
#   - SRM0
#   - LIF
#   - LIF discrete
# - Single ∈ Multi
#   - SRM0
#   - LIF
#   - LIF discrete
# - Sparse networks
#   - Fully connected
#   - Sparse

# Tests that could still be added (separate file):
# PSTH match HDR in limit (sensible rtol)
# Matching statistics (FR over long simulation)
# Cascade is generalisation of ordinary


@testset verbose=true "All tests" begin

@testset verbose=true "Input generation" begin
    g = global_parameters(
        dt = 1.0,
        T = 10.0,
        delay = 1.0
    )
    P = 3
    @test_nowarn generate_gaussian_input(P, g)
    @test_nowarn generate_gaussian_input(P, g, seed=1)

    @test_nowarn generate_step_input(P, g)
    @test_nowarn generate_step_input(P, g, onset_time=1.0, step_duration=g.T, seed=1)
    
    @test_nowarn generate_1D_step_input(P, g)
    @test_nowarn generate_1D_step_input(P, g, onset_time=1.0, step_duration=g.T, seed=1)
    
    @test_nowarn generate_multistep_input(P, g)
    @test_nowarn generate_multistep_input(P, g, onset_time=2.0, step_duration=3.0, seed=1)
    
    @test_nowarn generate_intermediate_step_to_gaussian_input(P, g)
    @test_nowarn generate_intermediate_step_to_gaussian_input(P, g, onset_time=0.0, gaussian_time=8.0, first_step_duration=3.0, seed=1)

    @test_nowarn generate_multistep_to_gaussian_input(P, g)
    @test_nowarn generate_multistep_to_gaussian_input(P, g, onset_time=0.0, gaussian_time=8.0, step_duration=3.0, seed=1)

    @test_nowarn generate_1D_step_to_gaussian_input(P, g, [1.0, 2.5, -0.3])
    @test_nowarn generate_1D_step_to_gaussian_input(P, g, [1.0, 2.5, -0.3], onset_time=0.0, step_duration=2.0, seed=1)

    @test_nowarn generate_fourier_input(P, g)
    @test_nowarn generate_fourier_input(P, g, decay_rate=2.6, seed=1)
end

@testset verbose=true "Homogeneous networks" begin
    # Setup: 100000 spiking neurons, step to gaussian input
    N = 100000
    g = global_parameters(
        dt = 1.0,
        T = 100.0,
        delay = 1.0
    )

    @testset verbose=true "SRM0" begin
        parameters = SRM0_parameters(abs = 5.0, u_rest = 0.0, theta = 20.0, delta=3.0, rho_0=1.0, tau_eta=20.0, s_max=80.0)
        
        # Generate input of multiple steps, followed by gaussian.
        step_heights = [1.25, 0.8] # relative to threshold
        external_input = generate_1D_step_to_gaussian_input(1, g, step_heights, onset_time=3.0, step_duration=30.0, seed=2)[:, 1] # flattened
        external_input .*= (parameters.theta - parameters.u_rest)
        simulation_params = sn_params_SRM0(external_input, parameters, g, N=N)

        h_s, did_spike = @test_nowarn run_single_spiking(simulation_params, seed=1)
        PSTH = mean(did_spike, dims=(2))[:, 1] ./ g.dt

        h_hdr, rate_hdr = @test_nowarn run_single_history_dependent_rate(simulation_params)
        h_or, _ = @test_nowarn run_single_ordinary_rate(simulation_params)
        @test_nowarn run_single_cascade_rate(simulation_params) # not compared to others as h is constructed differently

        # Test if all models process input equivalently
        @test isapprox(h_s, h_hdr, atol=1e-10)
        @test isapprox(h_s, h_or, atol=1e-10)

        # Test if HDR roughly approximates PSTH
        @test isapprox(PSTH, rate_hdr, rtol=0.05)
    end
    @testset verbose=true "LIF" begin
        parameters = LIF_parameters(abs=5*g.dt, u_rest=5.0, u_reset=-10.0, delta=4.0, theta=22.0, rho_0=1.0, s_max=80.0)
        parameters_discrete = LIF_parameters_discrete(k_abs=5, u_rest=5.0, u_reset=-10.0, delta=4.0, theta=22.0, rho_0=1.0, k_max=round(Int, 80.0/g.dt), g=g)
        
        step_heights = [1.25, 0.8] # relative to threshold
        external_input = generate_1D_step_to_gaussian_input(1, g, step_heights, onset_time=3.0, step_duration=30.0, seed=2)[:, 1] # flattened
        external_input .*= (parameters.theta - parameters.u_rest)
        simulation_params = sn_params_LIF(external_input, parameters, g, N=N)
        simulation_params_disc = sn_params_LIF(external_input, parameters_discrete, g, N=N)

        h_s, did_spike = @test_nowarn run_single_spiking(simulation_params, seed=1)
        h_s_disc, did_spike_disc = @test_nowarn run_single_spiking(simulation_params_disc, seed=1)
        
        # Test if discrete LIF is identical to normal aligned to dt
        @test isapprox(h_s, h_s_disc, atol=1e-10)
        @test isequal(did_spike, did_spike_disc)


        PSTH = mean(did_spike, dims=(2))[:, 1] ./ g.dt
        h_hdr, rate_hdr = @test_nowarn run_single_history_dependent_rate(simulation_params)

        # Test if all models process input equivalently
        @test isapprox(h_s, h_hdr, atol=1e-10)

        # Test if HDR roughly approximates PSTH
        @test isapprox(PSTH, rate_hdr, rtol=0.5) # probably remove this and move to separate test file for quality checks
    end
end


@testset verbose=true "Multilayer networks" begin
    # Setup: 50 neurons per layer, P=4, 3 layers
    # Test if all multilayer implementations match
    g = global_parameters(
        dt = 1.0,
        T = 50.0,
        delay = 1.0
    )
    external_input = generate_gaussian_input(4, g, seed=1)

    @testset verbose=true "SRM0" begin
        network_params = generate_ff_params_SRM0(50, 4, 3, external_input, α=30, J=1.4, g=g, seed=1)

        h_s, _, _, _ = @test_nowarn run_spiking(network_params, seed=1)
        h_hdr, _, _, _ = @test_nowarn run_history_dependent_rate(network_params)
        h_or, h_out_or, rate_or, _ = @test_nowarn run_ordinary_rate(network_params) # tau = 10.0 ms by default
        h_orc, h_out_orc, rate_orc, _ = @test_nowarn run_ordinary_rate_cascade(network_params) # kernel_duration = 100.0 ms by default
        h_lnc, _, _, _ = @test_nowarn run_cascade_rate(network_params) # linearisation_fraction = 1 by default

        # Test if layer 1 input potentials is same across models
        @test isapprox(h_s[:, 1, :], h_hdr[:, 1, :], atol=1e-10)
        @test isapprox(h_s[:, 1, :], h_or[:, 1, :], atol=1e-10)
        @test isapprox(h_s[:, 1, :], h_lnc[:, 1, :], atol=1e-10)

        # Test for ordinary rate if diff.eq. method is similar to kernel method
        @test isapprox(h_or, h_orc, rtol=1e-2)
        @test isapprox(h_out_or, h_out_orc, rtol=1e-2)
        @test isapprox(rate_or, rate_orc, rtol=1e-2)
    end

    @testset verbose=true "LIF" begin
        network_params = generate_ff_params_LIF(50, 4, 3, external_input, discrete=false, α=30, J=1.4, g=g, seed=1)

        h_s, _, _, _ = @test_nowarn run_spiking(network_params, seed=1)
        h_hdr, _, _, _ = @test_nowarn run_history_dependent_rate(network_params)
        h_or, _, _, _ = @test_nowarn run_ordinary_rate(network_params) # tau = 10.0 by default
        h_lnc, _, _, _ = @test_nowarn run_cascade_rate(network_params) # linearisation_fraction = 1 by default

        # Test if layer 1 input potentials is same across models
        @test isapprox(h_s[:, 1, :], h_hdr[:, 1, :], atol=1e-10)
        @test isapprox(h_s[:, 1, :], h_or[:, 1, :], atol=1e-10)
        @test isapprox(h_s[:, 1, :], h_lnc[:, 1, :], atol=1e-10)
    end

    @testset verbose=true "LIF discrete" begin
        network_params = generate_ff_params_LIF(50, 4, 3, external_input, discrete=true, α=30, J=1.4, g=g, seed=1)

        h_s, _, _, _ = @test_nowarn run_spiking(network_params, seed=1)
        h_hdr, _, _, _ = @test_nowarn run_history_dependent_rate(network_params)
        h_or, _, _, _ = @test_nowarn run_ordinary_rate(network_params) # tau = 10.0 by default
        h_lnc, _, _, _ = @test_nowarn run_cascade_rate(network_params) # linearisation_fraction = 1 by default

        # Test if layer 1 input potentials is same across models
        @test isapprox(h_s[:, 1, :], h_hdr[:, 1, :], atol=1e-10)
        @test isapprox(h_s[:, 1, :], h_or[:, 1, :], atol=1e-10)
        @test isapprox(h_s[:, 1, :], h_lnc[:, 1, :], atol=1e-10)
    end
end

@testset verbose=true "Single ∈ Multi" begin
    # Setup: 20 homogeneous neurons receiving same input
    # Test if multilayer matches single-neuron implementation
    N = 20
    g = global_parameters(
        dt = 1.0,
        T = 10.0,
        delay = 1.0
    )
    step_heights = [1.25, 0.8] # relative to threshold
    external_input_hom = 20*generate_1D_step_to_gaussian_input(1, g, step_heights, onset_time=3.0, step_duration=30.0, seed=2) # not flattened yet

    @testset verbose=true "SRM0" begin
        # construct homogeneous network parameters
        parameters = SRM0_parameters(abs = 5.0, u_rest = 0.0, theta = 20.0, delta=3.0, rho_0=1.0, tau_eta=20.0, s_max=80.0)
        simulation_params = sn_params_SRM0(external_input_hom[:, 1], parameters, g, N=N)
        network_params_s = ff_params_SRM0(ones(1, 1, N), ones(1, 1, N), 1.0, external_input_hom, fill(parameters, (1, N)), DEFAULT_SRM0_PARAMETERS, g)
        network_params_r = ff_params_SRM0(ones(1, 1, 1), ones(1, 1, 1), 1.0, external_input_hom, fill(parameters, (1, 1)), DEFAULT_SRM0_PARAMETERS, g)

        # run networks
        h_s, did_spike = run_single_spiking(simulation_params, seed=1)
        h_hdr, rate_hdr = run_single_history_dependent_rate(simulation_params)
        h_or, rate_or = run_single_ordinary_rate(simulation_params)
        h_lnc, rate_lnc = run_single_cascade_rate(simulation_params)

        h_s_net, _, did_spike_net, _ = @test_nowarn run_spiking(network_params_s, seed=1)
        h_hdr_net, _, rate_hdr_net, _ = @test_nowarn run_history_dependent_rate(network_params_r)
        h_or_net, _, rate_or_net, _ = @test_nowarn run_ordinary_rate(network_params_r)
        _, _, rate_lnc_net, _ = @test_nowarn run_cascade_rate(network_params_r) # only compare rate; h is constructed differently
        
        @test isapprox(h_s, h_s_net[:, 1, 1], atol=1e-10)
        @test isequal(did_spike, did_spike_net[:, 1, :])
        @test isapprox(h_hdr, h_hdr_net[:, 1, 1], atol=1e-10)
        @test isapprox(rate_hdr, rate_hdr_net[:, 1, 1], atol=1e-10)
        @test isapprox(h_or, h_or_net[:, 1, 1], atol=1e-10)
        @test isapprox(rate_or, rate_or_net[:, 1, 1], atol=1e-10)
        @test isapprox(rate_lnc, rate_lnc_net[:, 1, 1], atol=1e-10)
    end

    @testset verbose=true "LIF" begin
        # construct homogeneous network parameters
        parameters = LIF_parameters(abs=5*g.dt, u_rest=5.0, u_reset=-10.0, delta=4.0, theta=22.0, rho_0=1.0, s_max=80.0)
        simulation_params = sn_params_LIF(external_input_hom[:, 1], parameters, g, N=N)
        network_params_s = ff_params_LIF(ones(1, 1, N), ones(1, 1, N), 1.0, external_input_hom, fill(parameters, (1, N)), DEFAULT_LIF_PARAMETERS, g)
        network_params_hdr = ff_params_LIF(ones(1, 1, 1), ones(1, 1, 1), 1.0, external_input_hom, fill(parameters, (1, 1)), DEFAULT_SRM0_PARAMETERS, g)

        # run networks
        h_s, did_spike = run_single_spiking(simulation_params, seed=1)
        h_hdr, rate_hdr = run_single_history_dependent_rate(simulation_params)
        h_s_net, _, did_spike_net, _ = @test_nowarn run_spiking(network_params_s, seed=1)
        h_hdr_net, _, rate_hdr_net, _ = @test_nowarn run_history_dependent_rate(network_params_hdr)
        
        @test isapprox(h_s, h_s_net[:, 1, 1], atol=1e-10)
        @test isapprox(h_hdr, h_hdr_net[:, 1, 1], atol=1e-10)
        @test isequal(did_spike, did_spike_net[:, 1, :])
        @test isapprox(rate_hdr, rate_hdr_net[:, 1, 1], atol=1e-10)
    end

    @testset verbose=true "LIF discrete" begin
        # construct homogeneous network parameters
        parameters = LIF_parameters_discrete(k_abs=5, u_rest=5.0, u_reset=-10.0, delta=4.0, theta=22.0, rho_0=1.0, k_max=round(Int, 80.0/g.dt), g=g)
        simulation_params = sn_params_LIF(external_input_hom[:, 1], parameters, g, N=N)
        network_params_s = ff_params_LIF(ones(1, 1, N), ones(1, 1, N), 1.0, external_input_hom, fill(parameters, (1, N)), DEFAULT_LIF_PARAMETERS, g)
        network_params_hdr = ff_params_LIF(ones(1, 1, 1), ones(1, 1, 1), 1.0, external_input_hom, fill(parameters, (1, 1)), DEFAULT_SRM0_PARAMETERS, g)

        # run networks
        h_s, did_spike = run_single_spiking(simulation_params, seed=1)
        h_hdr, rate_hdr = run_single_history_dependent_rate(simulation_params)
        h_s_net, _, did_spike_net, _ = @test_nowarn run_spiking(network_params_s, seed=1)
        h_hdr_net, _, rate_hdr_net, _ = @test_nowarn run_history_dependent_rate(network_params_hdr)
        
        @test isapprox(h_s, h_s_net[:, 1, 1], atol=1e-10)
        @test isapprox(h_hdr, h_hdr_net[:, 1, 1], atol=1e-10)
        @test isequal(did_spike, did_spike_net[:, 1, :])
        @test isapprox(rate_hdr, rate_hdr_net[:, 1, 1], atol=1e-10)
    end
end

@testset verbose=true "Sparse networks (SRM0)" begin
    # Setup: 50 neurons per layer, K=10 and K=50, P=1, 2 hidden layers
    g = global_parameters(
        dt = 1.0,
        T = 10.0,
        delay = 1.0
    )
    # Give extremely strong input to force spiking
    external_input = 5*generate_1D_step_input(1, g, onset_time=0.0, step_duration=g.T)

    @testset verbose=true "Fully connected" begin
        network_params_sparse = generate_ff_params_SRM0_sparse(50, 1, 50, 2, external_input, α=30, J=1.0, g=g, seed=1)
        network_params = generate_ff_params_SRM0(50, 1, 2, external_input, α=30, J=1.0, g=g, seed=1)

        # Test if spiking implementation is identical to non-sparse implementation
        h_s_sparse, h_out_s_sparse, did_spike_sparse = @test_nowarn run_spiking(network_params_sparse, seed="nonsparse")
        h_s, h_out_s, did_spike, _ = run_spiking(network_params, seed="nonsparse")
        @test isapprox(h_s_sparse, h_s, atol=1e-10)
        @test isapprox(h_out_s_sparse, h_out_s, atol=1e-10)
        @test isequal(did_spike_sparse, did_spike)

        # Idem for HDR
        h_hdr_sparse, h_out_hdr_sparse, rate_hdr_sparse = @test_nowarn run_history_dependent_rate(network_params_sparse)
        h_hdr, h_out_hdr, rate_hdr, _ = run_history_dependent_rate(network_params)
        @test isapprox(h_hdr_sparse, h_hdr, atol=1e-10)
        @test isapprox(h_out_hdr_sparse, h_out_hdr, atol=1e-10)
        @test isapprox(rate_hdr_sparse, rate_hdr, atol=1e-10)

        # No need to check layer 1 again between spiking and hdr, as this is implied by this+previous test
    end

    @testset verbose=true "Sparse" begin
        network_params_sparse = generate_ff_params_SRM0_sparse(50, 1, 10, 2, external_input, α=30, J=1.4, g=g, seed=1)
        network_params = generate_ff_params_SRM0(50, 1, 2, external_input, α=30, J=1.4, g=g, seed=1)

        # Spiking
        _, h_out_s_sparse, did_spike_sparse = @test_nowarn run_spiking(network_params_sparse, seed="sparse")
        _, h_out_s, did_spike, _ = run_spiking(network_params, seed="sparse")

        @test isequal(did_spike_sparse[:, 1, :], did_spike[:, 1, :]) # only layer 1 should match as seed is same
        @test !isapprox(h_out_s_sparse, h_out_s, atol=1e-10)

        # HDR
        _, h_out_hdr_sparse, rate_hdr_sparse = @test_nowarn run_history_dependent_rate(network_params_sparse)
        _, h_out_hdr, rate_hdr, _ = run_history_dependent_rate(network_params)

        @test isapprox(rate_hdr_sparse[:, 1, :], rate_hdr[:, 1, :], atol=1e-10) # only layer 1 should match as seed is same
        @test !isapprox(h_out_hdr_sparse, h_out_hdr, atol=1e-10)
    end
end

end