using RenewalRate
using StatsBase: mean
using Test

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
        simulation_params = sn_params{SRM0}(external_input, parameters, g, N=N)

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
        simulation_params = sn_params{LIF}(external_input, parameters, g, N=N)
        simulation_params_disc = sn_params{LIF_discrete}(external_input, parameters_discrete, g, N=N)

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
