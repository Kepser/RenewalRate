# using Pkg
# Pkg.activate("/mnt/lcncluster/smeets/renewalrate")
# Pkg.instantiate()

using StatsBase: mean, std, var # for mean, var, ...
import Random # to set the random seed
using RenewalRate

println("Used threads: ", Threads.nthreads())

#sim_path = "../simulations/"

# make folders if they do not exist yet
#mkpath(sim_path)

P = 20
N = 8000
n_layers = 3

# Note: Multistep input is robust against chaning dt and T (not P)
# Neuron embedding and parameters are robust to chaning N (if n_layers=1) (not P)

g = global_parameters(
    dt = 1.0,   # ms
    T = 300.0,  # ms
    delay = 1.0 # ms, should be at least max(dt) in simulation
)
t_array = g.dt*range(0, g.n_steps)

#############################################################
# Naming conventions:                                       #
#                                                           #
#  s - Spiking network                                      #
# ms - Trial averaged spiking network (over n_trials)       #
# cr - Conventional rate network (stationary gain function) #
# gr - Generalised rate network                             #
# ln - Linear Nonlinear Cascade network                     #
#############################################################


println("Generating parameters for P=$P, N=$N...")
# With tau_eta = 20ms J needs to be increased to prevent loss of signal!
external_input = generate_gaussian_input(P, g, seed=1)
network_params = generate_ff_params_SRM0(N, P, n_layers, external_input, α=30, J=1.4, g=g, seed=1)

println("Running networks...")
h_ln, h_out_ln, rate_ln, all_lambda_ln = run_cascade_rate(network_params, show_progress=true, linearisation_fraction=-0.1)
h_cr, h_out_cr, rate_cr, all_lambda_cr = run_ordinary_rate(network_params, show_progress=true)
h_cro, h_out_cro, rate_cro, all_lambda_cro = run_ordinary_rate(network_params, show_progress=true, tau=6.0)
h_gr, h_out_gr, rate_gr, all_lambda_gr = run_history_dependent_rate(network_params, show_progress=true)
h_s, h_out_s, did_spike, all_lambda_s = run_spiking(network_params, seed=1, show_progress=true)

println("Done!\n")

println("Spikes per layer:\t Var:")
for layer in 1:n_layers
    println(sum(did_spike[:, layer, :]), "\t\t", mean(var(h_s[:, layer, :], dims=(1))))
end
println("\t\t", mean(var(h_out_s, dims=(1))))


NMSE_ln = round(mean(NMSE(h_out_s, h_out_ln)), digits=4)
NMSE_cr = round(mean(NMSE(h_out_s, h_out_cr)), digits=4)
NMSE_cro = round(mean(NMSE(h_out_s, h_out_cro)), digits=4)
NMSE_gr = round(mean(NMSE(h_out_s, h_out_gr)), digits=4)
println("\n\nNMSE:
$NMSE_ln - Linear-nonlinear cascade
$NMSE_cr - Naive rate
$NMSE_cro - Naive rate (optimised)
$NMSE_gr - Generalised rate")