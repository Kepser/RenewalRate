using RenewalRate
using Test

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