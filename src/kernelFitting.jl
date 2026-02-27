"""
Discrete-time exponential decay kernel built with forward-Euler integration:

    base[t] = base[t-1] + dt/tau * (-base[t-1])

Then normalized to sum to 1.

- ts: a vector of time points (only its length matters)
- tau: time constant (same units as dt)
"""
function exp_base(ts::AbstractVector, tau::Real; normalise::Bool=true)
    n = length(ts)
    dt = ts[2] - ts[1]  # infer dt from ts
    base = zeros(Float64, n)
    base[1] = 1.0
    @inbounds for i in 2:n
        base[i] = base[i-1] + (dt / tau) * (-base[i-1])
    end

    if normalise
        base ./= sum(base)
    end
    return base
end

function calculate_target_potential(I::AbstractVector{Float64}, r::AbstractVector{Float64}, h_range::AbstractVector{Float64}, p::AbstractParameters, g::global_parameters)
    # Per neuron function
    size(I) == size(r) || throw(ArgumentError("Input and rate must have same shape!"))
    gain_curve = gain(h_range, p, g) # compute gain for each value in h_range

    # Interpolate to find inverse (relative to resting potential!)
    unique_ids = unique(i -> gain_curve[i], eachindex(gain_curve)) # for large h the gain curve is flat, making the inverse ill-defined
    inverse_lerp = linear_interpolation(gain_curve[unique_ids], h_range[unique_ids] .- p.u_rest, extrapolation_bc = Flat()) # outside region = nearest point value

    # Find target by applying inverse pointwise, such that rate_hdr[t] ≈ gain(h_target[t], ...)
    return inverse_lerp(r)
end
function calculate_target_potential(I::AbstractArray{Float64}, r::AbstractArray{Float64}, h_range::AbstractVector{Float64}, p::AbstractArray{<:AbstractParameters}, g::global_parameters; show_progress=false)
    # Function for all neurons at once
    size(I) == size(r) || throw(ArgumentError("Input I and rate r must have same shape!"))
    size(p) == Base.tail(size(r)) || throw(ArgumentError("Parameters p must have same shape as rate r tail!"))

    h_target = similar(r)
    tail_shape = Base.tail(size(r))  # drops the first dimension
    
    progress = Progress(prod(tail_shape), showspeed=true, dt=0.5, desc="Find targets:", enabled=show_progress)
    update!(progress, 0)
    Threads.@threads for CI in CartesianIndices(tail_shape)
        h_target[:, CI] = calculate_target_potential(view(I, :, CI), view(r, :, CI), h_range, p[CI], g)
        next!(progress)
    end
    finish!(progress)
    return h_target
end

"""
Solve equality-constrained least squares:

    minimize ||y - X*β||²  subject to  1'β = 1

Supports:
- batch (k) of independent problems: X is (n,p,k), y is (n,k)

Returns:
- batch (k) of β: (p,k)
"""
function constrained_ls(X::AbstractArray, y::AbstractArray; log::Bool=false)
    n, p, k = size(X)
    size(y, 1) == n || throw(ArgumentError("For 3D X, y must have first dimension n. Got size(y,1)=$(size(y,1)), n=$n."))
    size(y, 2) == k || throw(ArgumentError("For 3D X, y must be (n,k). Got size(y)=$(size(y)), expected (n,$k)."))

    A = ones(1, p)
    b = 1.0

    β = zeros(eltype(X), p, k)
    # Solve each independent problem
    @inbounds for kk in 1:k
        Xk = view(X, :, :, kk)
        yk = view(y, :, kk)
        H = Xk' * Xk
        f = Xk' * yk
        KKT = zeros(eltype(X), p+1, p+1)
        KKT[1:p, 1:p] .= H
        KKT[1:p, p+1] .= vec(A')      # (p)
        KKT[p+1, 1:p] .= vec(A)       # (p)
        rhs = zeros(eltype(X), p+1)
        rhs[1:p] .= f
        rhs[p+1] = b
        sol = KKT \ rhs
        β[:, kk] .= sol[1:p]
        if log
            resid = rhs - KKT * sol
            println("k=$kk error: ", norm(resid), " | constraint: ", abs(resid[p+1]))
        end
    end
    return β
end


"""
Compose design tensor X and target y for batched fitting.

# Inputs
- inp_h with shape (T, L, N):
  Time-varying input potential for each neuron in a feedforward network, where
  T is the number of time samples, L the number of layers, and N the number
  of neurons per layer. Each neuron's time series is processed independently.
- target_y with shape (T, L, N):
  Time-varying target output corresponding to inp_h, with identical shape.
- bases with shape (N_base, T_base):
  Set of temporal basis functions (rows) spanning a history window of length
  T_base. For each time index, the most recent T_base samples are projected
  onto these bases, producing N_base regressors.

# Outputs
- X with shape (T_out, N_base, N_tot) where T_out = T - T_base + 1 and
  N_tot = L * N:
  Design tensor for batched fitting. For each time point and each neuron
  (layer × neuron index), X[t, :, j] contains the N_base basis-projected
  features computed from that neuron's input history window.
  This is equivalent to applying the same bank of temporal convolutions
  (defined by bases) independently to each neuron's input trace.
- y with shape (T_out, N_tot):
  Target outputs aligned to X, i.e. target_y flattened over (L, N) and
  truncated to match the valid time range.

# Notes
The first T_base - 1 time points are discarded because there is insufficient
history to form a full length-T_base window. Therefore, outputs are aligned
to times t = T_base:T (1-based indexing).

"""
function compose_Xy4ls(inp_h::AbstractArray, target_y::AbstractArray, bases::AbstractMatrix; show_progress::Bool=false)
    ndims(inp_h) == 3 || throw(ArgumentError("inp_h must be 3D (T,L,N). Got ndims=$(ndims(inp_h))."))
    size(target_y) == size(inp_h) || throw(ArgumentError("target_y must have same shape as inp_h."))

    N_base, T_base = size(bases)
    T, L, N = size(inp_h)
    N_tot = L * N

    # combine neurons across layers (T,L,N) -> (T, N_tot) 
    inp2 = reshape(inp_h, T, N_tot)
    tar2 = reshape(target_y, T, N_tot)

    T_out = T - T_base + 1
    T_out > 0 || throw(ArgumentError("T_base ($T_base) cannot exceed T ($T)."))

    X = zeros(eltype(inp_h), T_out, N_base, N_tot)

    # reverse bases in time dimension, now bases[:,1] is the oldest time point
    bases_r = reverse(bases, dims=2) 
    # compose X
    progress = Progress(T-T_base, showspeed=true, dt=1, desc="Find X:", enabled=show_progress)
    for ti in T_base:T
        seg = @view inp2[ti-T_base+1:ti, :]          # (T_base, N_tot)
        X[ti-(T_base-1), :, :] .= bases_r * seg      # (N_base, N_tot)
        next!(progress) # update progress bar
    end
    finish!(progress)

    y = tar2[T_base:T, :]                            # (T_out, N_tot)
    return X, y
end