using RenewalRate
using Test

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
    external_input_hom = 20*generate_1D_step_to_gaussian_input(1, g, step_heights, onset_time=3.0, step_duration=30.0, seed="input") # not flattened yet

    @testset verbose=true "SRM0" begin
        # construct homogeneous network parameters
        parameters = SRM0_parameters(abs = 5.0, u_rest = 0.0, theta = 20.0, delta=3.0, rho_0=1.0, tau_eta=20.0, s_max=80.0)
        simulation_params = sn_params{SRM0}(external_input_hom[:, 1], parameters, g, N=N)
        network_params_s = ff_params{SRM0}([ones(N, 1)], [ones(1, N)], 1.0, external_input_hom, fill(parameters, (1, N)), DEFAULT_SRM0_PARAMETERS, g)
        network_params_r = ff_params{SRM0}([ones(1, 1)], [ones(1, 1)], 1.0, external_input_hom, fill(parameters, (1, 1)), DEFAULT_SRM0_PARAMETERS, g)

        # run networks
        h_s, did_spike = run_single_spiking(simulation_params, seed=1)
        h_hdr, rate_hdr = run_single_history_dependent_rate(simulation_params)
        h_or, rate_or = run_single_ordinary_rate(simulation_params)
        h_lnc, rate_lnc = run_single_cascade_rate(simulation_params)

        h_s_net, _, did_spike_net, _ = run_spiking(network_params_s, seed=1) # will give warning as P=n_layers=1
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
        simulation_params = sn_params{LIF}(external_input_hom[:, 1], parameters, g, N=N)
        network_params_s = ff_params{LIF}([ones(N, 1)], [ones(1, N)], 1.0, external_input_hom, fill(parameters, (1, N)), DEFAULT_LIF_PARAMETERS, g)
        network_params_r = ff_params{LIF}([ones(1, 1)], [ones(1, 1)], 1.0, external_input_hom, fill(parameters, (1, 1)), DEFAULT_LIF_PARAMETERS, g)

        # run networks
        h_s, did_spike = run_single_spiking(simulation_params, seed=1)
        h_hdr, rate_hdr = run_single_history_dependent_rate(simulation_params)
        h_s_net, _, did_spike_net, _ = run_spiking(network_params_s, seed=1) # will give warning as P=n_layers=1
        h_hdr_net, _, rate_hdr_net, _ = @test_nowarn run_history_dependent_rate(network_params_r)
        
        @test isapprox(h_s, h_s_net[:, 1, 1], atol=1e-10)
        @test isapprox(h_hdr, h_hdr_net[:, 1, 1], atol=1e-10)
        @test isequal(did_spike, did_spike_net[:, 1, :])
        @test isapprox(rate_hdr, rate_hdr_net[:, 1, 1], atol=1e-10)
    end

    @testset verbose=true "LIF discrete" begin
        # construct homogeneous network parameters
        parameters = LIF_parameters_discrete(k_abs=5, u_rest=5.0, u_reset=-10.0, delta=4.0, theta=22.0, rho_0=1.0, k_max=round(Int, 80.0/g.dt), g=g)
        simulation_params = sn_params{LIF_discrete}(external_input_hom[:, 1], parameters, g, N=N)
        network_params_s = ff_params{LIF_discrete}([ones(N, 1)], [ones(1, N)], 1.0, external_input_hom, fill(parameters, (1, N)), DEFAULT_LIF_PARAMETERS_DISCRETE, g)
        network_params_r = ff_params{LIF_discrete}([ones(1, 1)], [ones(1, 1)], 1.0, external_input_hom, fill(parameters, (1, 1)), DEFAULT_LIF_PARAMETERS_DISCRETE, g)

        # run networks
        h_s, did_spike = run_single_spiking(simulation_params, seed=1)
        h_hdr, rate_hdr = run_single_history_dependent_rate(simulation_params)
        h_s_net, _, did_spike_net, _ = run_spiking(network_params_s, seed=1) # will give warning as P=n_layers=1
        h_hdr_net, _, rate_hdr_net, _ = @test_nowarn run_history_dependent_rate(network_params_r)
        
        @test isapprox(h_s, h_s_net[:, 1, 1], atol=1e-10)
        @test isapprox(h_hdr, h_hdr_net[:, 1, 1], atol=1e-10)
        @test isequal(did_spike, did_spike_net[:, 1, :])
        @test isapprox(rate_hdr, rate_hdr_net[:, 1, 1], atol=1e-10)
    end
end