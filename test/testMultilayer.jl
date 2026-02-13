using RenewalRate
using Test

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
        network_params = generate_ff_params(SRM0, 50, 4, 3, external_input, α=30, J=1.4, g=g, seed=1)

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
        network_params = generate_ff_params(LIF, 50, 4, 3, external_input, α=30, J=1.4, g=g, seed=1)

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
        network_params = generate_ff_params(LIF_discrete, 50, 4, 3, external_input, α=30, J=1.4, g=g, seed=1)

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