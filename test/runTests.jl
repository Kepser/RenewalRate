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
# - Online

# Tests that could still be added (separate file):
# PSTH match HDR in limit (sensible rtol)
# Matching statistics (FR over long simulation)
# Cascade is generalisation of ordinary


@testset verbose=true "All tests" begin

include("testInput.jl")
include("testHomogeneous.jl")
include("testMultilayer.jl")
include("testSingleMulti.jl")
include("testSparse.jl")
include("testOnline.jl")

end