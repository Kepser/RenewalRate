using RenewalRate
using RenewalRate: exp_base
using Test

@testset verbose=true "Online = Offline" begin
    # Setup: 50 neurons per layer, P=4, 3 layers
    # Test if online implementation matches offline implementation
    g = global_parameters(
        dt = 1.0,
        T = 50.0,
        delay = 1.0
    )

    external_input = generate_gaussian_input(4, g, seed="input1")

    for model in [LIF, LIF_discrete, SRM0]
        modelname = replace(string(model), "_parameters" => "")
        @testset verbose=true "$modelname" begin
            network_params = generate_ff_params(model, 50, 4, 3, external_input, α=30, J=1.4, g=g, seed="params1")

            # Generate global kernel with fast tau_mem, same size as 
            global_kernel = exp_base(g.dt*range(0, g.n_steps), 6.0, normalise=false) ./ 6.0 # No reverse here!
            h_s_online, h_out_s_online, did_spike_online, lambda_s_online, h_hdr_online, h_out_hdr_online, rate_hdr_online, lambda_hdr_online, h_ln_online, h_out_ln_online, rate_ln_online, lambda_ln_online = @test_nowarn run_spiking_vs_history_dependent_rate_vs_cascade_online(network_params, global_kernel, seed="spiking1", output_all=true)

            # Reverse here!
            reverse!(global_kernel) # reverse such that kernel[end] = κ(0)

            h_s, h_out_s, did_spike, lambda_s = run_spiking(network_params, seed="spiking1")
            h_hdr, h_out_hdr, rate_hdr, lambda_hdr = run_history_dependent_rate(network_params)
            h_ln, h_out_ln, rate_ln, lambda_ln = run_cascade_rate(network_params, global_kernel)

            # FOR LIF: Spiking and ln match, but not yet HDR. To be debugged.

            # Test similarity
            @test isapprox(h_s, h_s_online)
            @test isapprox(h_out_s, h_out_s_online)
            @test isequal(did_spike, did_spike_online)
            @test isapprox(lambda_s, lambda_s_online)
            
            @test isapprox(h_hdr, h_hdr_online)
            @test isapprox(h_out_hdr, h_out_hdr_online)
            @test isapprox(rate_hdr, rate_hdr_online)
            @test isapprox(lambda_hdr, lambda_hdr_online)
            
            @test isapprox(h_ln, h_ln_online)
            @test isapprox(h_out_ln, h_out_ln_online)
            @test isapprox(rate_ln, rate_ln_online)
            @test isapprox(lambda_ln, lambda_ln_online)
        end
    end
end