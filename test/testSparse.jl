using RenewalRate
using Test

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
        network_params_sparse = generate_ff_params_sparse(SRM0, 50, 1, 50, 2, external_input, α=30, J=1.0, g=g, seed=1)
        network_params = generate_ff_params(SRM0, 50, 1, 2, external_input, α=30, J=1.0, g=g, seed=1)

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
        network_params_sparse = generate_ff_params_sparse(SRM0, 50, 1, 10, 2, external_input, α=30, J=1.4, g=g, seed=1)
        network_params = generate_ff_params(SRM0, 50, 1, 2, external_input, α=30, J=1.4, g=g, seed=1)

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