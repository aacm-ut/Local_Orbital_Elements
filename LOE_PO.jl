using ThreeBodyProblem
using DifferentialEquations
using TaylorIntegration
using LinearAlgebra
using ProgressMeter
using GLMakie

MU = 0.01215058560962404
EM_KM = 384400
EM_SECONDS = 27.321661 * 24 * 3600 / (2 * pi)
EM_DAYS = 27.321661 / (2 * pi)


struct NormalForm_PO
    x_ref::Vector{Float64}
    t_ref::Float64
    c_ref::Float64
    phase_space::JetSpace
    F_loe::Vector{TaylorN{ComplexF64}}
    T_loe::TaylorN{ComplexF64}
    F_k::Vector{TaylorN{ComplexF64}}
    T_map::TaylorN{ComplexF64}
    C_map::Vector{TaylorN{ComplexF64}}
    C_map_inv::Vector{TaylorN{ComplexF64}}
    DX_map::Vector{TaylorN{ComplexF64}}
    eigval::Vector{TaylorN{ComplexF64}}
    eigvec::Matrix{TaylorN{ComplexF64}}
    rho::Float64
    spectrum_type::Int64  # == number of center-type motion (0, 1 or 2)
    u_section::Vector{Float64}
    H::Matrix{Float64}
end


function jacobi_const(x)
    r1 = ((x[1]+MU)^2 + x[2]^2 + x[3]^2) ^ (1/2)
    r2 = ((x[1]-(1-MU))^2 + x[2]^2 + x[3]^2) ^ (1/2)
    return x[1]^2 + x[2]^2 + 2*(1-MU)/r1 + 2*MU/r2 - (x[4]^2 + x[5]^2 + x[6]^2)
end


const M1  = 1 - MU
const M2  = MU
@taylorize function crtbp_eq!(dx, x, p, t)
    xmu = MU + x[1]            # x + mu
    xm1 = M1 - x[1]      # (1 - mu) - x
    y2  = x[2]^2
    z2  = x[3]^2

    r1sq = ((xmu^2) + y2) + z2
    r2sq = ((xm1^2) + y2) + z2

    r1_3 = r1sq^1.5            # r1^3
    r2_3 = r2sq^1.5            # r2^3

    c1 = M1 / r1_3
    c2 = M2 / r2_3

    dx[1] = x[4]
    dx[2] = x[5]
    dx[3] = x[6]
    dx[4] = (((x[1] + (2 * x[5])) - (c1 * xmu)) + (c2 * xm1))
    dx[5] = (((x[2] - (2 * x[4])) - (c1 * x[2])) - (c2 * x[2]))
    dx[6] = -((c1 * x[3]) + (c2 * x[3]))
    return dx
end

function computeSTM(t0, tf, x0, mu; tol=1e-12)
    x0_aug = vcat(x0, reshape(I(6), 36, 1))
    prob_stm = ODEProblem(CR3BPstm!, x0_aug, [t0, tf], mu) # create the ODE problem
    sol_stm = solve(prob_stm, Vern9(), abstol=tol, reltol=tol) # integrate with the callback function
    xf_aug = sol_stm.u[end]
    xf = xf_aug[1:6]
    stm = reshape(xf_aug[7:42], 6, 6)
    return stm, xf
end


function dvy_jacobi(x, C)
    # vy_new = sqrt(C + vy^2 - C_new)
    dvy_new = sign(x[5]) * sqrt(jacobi_const(x) + x[5]^2 - C) - x[5]
    return dvy_new
end


function dvz_jacobi(x, C)
    # vz_new = sqrt(C + vz^2 - C_new)
    dvz_new = sign(x[6]) * sqrt(jacobi_const(x) + x[6]^2 - C) - x[6]
    return dvz_new
end


function y_section(dx, x, p, t)
    vy_ = constant_term(constant_term(x[5]))
    if vy_ > zero(typeof(vy_))
        return (false, x[2])
    else # Only stop at vy < 0
        return (true, x[2])
    end
end


function z_section(dx, x, p, t)
    vz_ = constant_term(constant_term(x[6]))
    if vz_ > zero(typeof(vz_))
        return (false, x[3])
    else # Only stop at vz < 0
        return (true, x[3])
    end
end


function section_H(u)
    n = u[4:6] / norm(u[4:6])
    # pick the axis least aligned with n
    a = argmin(abs.(n)) == 1 ? [1.0,0,0] : argmin(abs.(n)) == 2 ? [0,1.0,0] : [0,0,1.0]
    e1 = normalize(cross(n, a))
    e2 = cross(n, e1)
    Z = zeros(3)
    return [e1 e2 Z  Z;
            Z  Z  e1 e2]
end


function generic_section(dx, x, p, t)
    u = p  # versor = [px, py, pz, ux, uy, uz]
    u[4:6] /= norm(u[4:6])  # enforce unity magnitude

    # Velocity perpendicular to Poincare section
    v_p = constant_term(constant_term(x[4] * u[4] + x[5] * u[5] + x[6] * u[6]))

    # Equation of Section plane: (x - px) ux + (y - py) uy + (z - pz) uz = 0
    # Distance to the section
    d = ((x[1] - u[1]) * u[4] + (x[2] - u[2]) * u[5] + (x[3] - u[3]) * u[6]) / norm(u[4:6]) 
    if v_p > zero(typeof(v_p))  # Only stop at section with correct velocity direction
        return (true, d)
    else
        return (false, d)
    end
end


function generic_dv_jacobi(x, C, u)
    # vp_new = sqrt(C + vp^2 - C_new)
    u[4:6] /= norm(u[4:6])  # enforce unity magnitude
    v_p = x[4] * u[4] + x[5] * u[5] + x[6] * u[6]
    dvp_new = sign(v_p) * sqrt(jacobi_const(x) + v_p^2 - C) - v_p
    return dvp_new
end


function map_composition(A, B)
    return [evaluate(a, B) for a in A]
end


function denom_resonance_jc(i, j, eigval)
    log_li = log(eigval[i])
    log_lj = dot(j[1:4], log.(eigval))
    if abs(log_li - log_lj) < 1e-10
        return 0+0im
    else
        return eigval[i] - exp(log_lj)
    end
end


function param_matrix_mult(A, B)
    row_a, col_a = size(A)
    row_b, col_b = size(B)
    if abs(col_a - row_b) > 0
        println("Matrices of incompatible size ($(size(A)) and $(size(B)))")
        return nothing
    end
    zero_var = zero(A[1, 1] + B[1, 1])
    C = zeros(row_a, col_b) .* (zero_var + 0im)
    for i in 1:row_a
        for j in 1:col_b
            C[i, j] += sum(A[i, :] .* B[:, j])
        end
    end
    return C
end


function spectrum_type(eigval)
    """
    Identifies the spectrum type of a monodromy matrix (0: s x s; 1: s x c; 2: c x c)
    """
    type = 0  # saddle x saddle
    if abs(imag(eigval[1])) > 1e-6
        type += 1  # One center detected
    end
    inv_i = argmin(abs.(eigval .- 1/eigval[1]))
    eval = eigval[setdiff(eachindex(eigval), [1, inv_i])]
    if abs(imag(eval[1])) > 1e-6
        type += 1  # One center detected
    end

    eigval_idxs = zeros(4)
    if type === 0  # Saddle x Saddle
        # eigval order = [s1, u1, s2, u2]
        s1_idx = argmin(abs.(eigval))
        u1_idx = argmax(abs.(eigval))
        eval = eigval[setdiff(eachindex(eigval), [s1_idx, u1_idx])]
        s2_ = argmin(abs.(eval))
        s2_idx = argmin(abs.(eigval .- eval[s2_]))
        u2_ = argmax(abs.(eval))
        u2_idx = argmin(abs.(eigval .- eval[u2_]))
        eigval_idxs = [s1_idx; 
                       u1_idx;
                       s2_idx; 
                       u2_idx]

    elseif type === 1  # Saddle x Center
        # eigval order = [s, u, z1, z1_bar]
        eigval_idxs = [argmin(abs.(eigval)); 
                       argmax(abs.(eigval));
                       argmax(imag.(log.(eigval))); 
                       argmin(imag.(log.(eigval)))]

    else  # Center x Center
        # eigval order = [z1, z1_bar, z2, z2_bar]
        logeval = imag.(log.(eigval))
        z1_idx = argmax(logeval)
        z1b_idx = argmin(logeval)
        temp = logeval[setdiff(eachindex(logeval), [z1_idx, z1b_idx])]

        z2_ = argmax(temp)
        z2_idx = argmin(abs.(logeval .- temp[z2_]))
        z2b_ = argmin(temp)
        z2b_idx = argmin(abs.(logeval .- temp[z2b_]))
        eigval_idxs = [z1_idx; 
                       z1b_idx;
                       z2_idx; 
                       z2b_idx]
    end
    return type, eigval_idxs
end


function eigendecomp_energy(stm_JC, vars; ORDER=10)
    c1, c2, c3, c4, dJC = vars
    zero_var = zero(c1)
    eig = eigen(stm_JC([0, 0, 0, 0, 0]))
    lvec = inv(eig.vectors)  
    WAV = param_matrix_mult(lvec, param_matrix_mult(stm_JC, eig.vectors))

    # Correct the order of eigenvalues
    type, eigval_idxs = spectrum_type(eig.values)
    
    eigval = zeros(4) .* (zero_var + 0.0im)
    eigvec = zeros(4, 4) .* (zero_var + 0.0im)
    for (j, idx) in enumerate(eigval_idxs)
        a11 = WAV[idx, idx]
        a21 = WAV[1:end .!= idx, idx]
        a12 = WAV[idx, 1:end .!= idx]
        a22 = WAV[1:end .!= idx, 1:end .!= idx]
        # [f1; f2; f3] = f([c1; c2; c3](dJC), dJC) = 0
        f = a21 + (a22 - a11 .* I(3)) * [c1; c2; c3] - [c1; c2; c3] * a12' * [c1; c2; c3]
        # df = a22 - a11 .* I(3) - [c1; c2; c3] * a12'
        df = zeros(3, 3) .+ 0.0im  # .* (zero_var + 0im)
        for row in 1:3
            for col in 1:3
                v = zeros(Int, length(vars))
                v[col] = 1
                df[row, col] = getcoeff(f[row], v)
            end
        end
    
        # Solve for implicit z(dJC)
        z_k = -inv(df) * [getcoeff(f[i], [0, 0, 0, 0, 1])*dJC for i in 1:3]
        z_JC = z_k  # order 1
        for k in 2:ORDER
            f_k = map_composition(f, [z_JC; zero_var; dJC])
            z_k = -inv(df) * [getcoeff(f_k[i], [0, 0, 0, 0, k])*dJC^k for i in 1:3]
            z_JC = z_JC .+ z_k
        end
        # println(map_composition(f, [z_JC; zero_var; dJC]))
    
        # eigenpair as function of energy
        eigval[j] = a11 + a12' * z_JC
        eigvec[:, j] = eig.vectors[:, idx] + eig.vectors[:, 1:end .!= idx] * z_JC
    end
    return eigval, eigvec, type
end


function computeNF_section(orbit_dict, u_section; ORDER=10)
    x_ref = orbit_dict["x"]
    t_ref = orbit_dict["t"]
    c_ref = jacobi_const(x_ref)
    u_section[4:6] /= norm(u_section[4:6])

    # Creating phase space
    phase_space = JetSpace(order=ORDER, variables=[:c1, :c2, :c3, :c4, :dJC])
    c1, c2, c3, c4, dJC = variables(phase_space)
    vars = [c1, c2, c3, c4, dJC]
    num_vars = 5
    zero_var = zero(c1)

    # Transformation from section into full space
    H = section_H(u_section)  # 6 x 4 matrix

    # Dual state vector
    xi_ = [c1, c2, c3, c4]
    xTN = x_ref .+ H * xi_ 

    # Dual energy and variation of dvy
    cTN = c_ref + dJC
    dvn = generic_dv_jacobi(xTN, cTN, u_section)
    xTN[4:6] .+= dvn .* u_section[4:6] 

    # Integrating Jet until Poincaré section
    t0 = time()
    p = (u_section)
    solTN = taylorinteg(crtbp_eq!, generic_section, xTN, 0.0, 1.2*t_ref, 25, 1e-13, p; maxsteps=30000)
    println("Computed Jet transport in $(time() - t0) sec.")
    G_map_rv = solTN.xevents[end, :]
    T_map = solTN.tevents[end]

    # Transforming G map to 4 dims in complex variables
    G_map = H' * [G_map_rv[i] .- constant_term(G_map_rv[i]) for i in 1:6]
    G_map = [G_map; dJC] .+ 0im  # Complexify G

    # Compute periodic orbit family as a function of energy dJC
    # fam_map(x(dJC)) = 0 implicit function
    t0 = time()
    fam_map = H' * (G_map_rv - x_ref) - xi_   # == 0
    Dfam = zeros(4, 4)
    for row in 1:4
        for col in 1:4
            v = zeros(Int, num_vars)
            v[col] = 1
            # Dfam[row, col] = getcoeff(fam_map[var_idx[row]], v)
            Dfam[row, col] = getcoeff(fam_map[row], v)
        end
    end
    
    xi_fam_k = -inv(Dfam) * [getcoeff(fam_map[k], [0, 0, 0, 0, 1])*dJC for k in 1:4]
    xi_fam = xi_fam_k  # order 1

    for k in 2:ORDER
        fam_map_k_1 = map_composition(fam_map, [xi_fam; dJC])
        xi_fam_k = -inv(Dfam) * [getcoeff(fam_map_k_1[i], [0, 0, 0, 0, k])*dJC^k for i in 1:4]
        xi_fam = xi_fam .+ xi_fam_k
    end

    # G_map   = G_map(s, dJC)   = \phi(x_ref + s + dv(s, dJC), T(s, dJC)) - x_ref
    G_map = map_composition(G_map, [xi_fam .+ [c1, c2, c3, c4]; dJC]) - [xi_fam; zero_var]
    T_map = evaluate(T_map, [xi_fam .+ [c1, c2, c3, c4]; dJC])
    dvn = evaluate(dvn, [xi_fam .+ [c1, c2, c3, c4]; dJC])
    DX_map = H * (xi_fam .+ xi_) # from [xi, dJC] to dx
    DX_map[4:6] += dvn .* u_section[4:6]
    println("Computed neighboring family in $(time() - t0) sec.")

    # Diagonalize variables 
    # Energy is a parameter of the STM
    t0 = time()
    stm_JC = zeros(4, 4) .* zero_var
    for row in 1:4
        for col in 1:4
            v = zeros(Int, num_vars)
            v[col] = 1
            stm_JC[row, col] = stm_JC[row, col] + getcoeff(G_map[row], v) # order 0
            for k in 1:ORDER-1
                v[end] = Int(k)
                stm_JC[row, col] = stm_JC[row, col] + getcoeff(G_map[row], v) * dJC^k
            end
        end
    end

    # Eigendecomposition
    eigval_JC, eigvec_JC, type = eigendecomp_energy(stm_JC, vars; ORDER=ORDER)
    println("Eigendecomposition in $(time() - t0) sec.")

    # Create Map between nomalized and phase space variables
    rho = 9.19682074060983352e-03  # Scaling factor
    # t0 = time()
    # rho = compute_scaling_factor(orbit_dict, poincare_section, 1e-12; ORDER=ORDER)
    # println("Computed scaling factor in $(time() - t0) sec.")

    # c --> dx dz dvx dvz
    C_map = [rho .* eigvec_JC * [c1; c2; c3; c4]; (1+0im)*dJC]

    # dx dz dvx dvz --> c
    C_map_inv = inverse_map(C_map)

    t0 = time()

    # Transformation into 1st order normal form
    F_k = map_composition(C_map_inv, map_composition(G_map, C_map))

    # Iterative C.o.V
    for k in 2:ORDER
        c_k = copy(vars)
        for j in phase_space.coeff_table[k+1]  # j == multi index
            bj = zeros(ComplexF64, num_vars)
            for i in 1:4
                Rij = getcoeff(F_k[i], j)
                # denom = lambda_i - lambda^j
                # denom = denom_resonance(i, j, eigval, log_eigval)
                denom = denom_resonance_jc(i, j, eigval_JC([0, 0, 0, 0, 0]))
                if abs(denom) > 1e-10
                    bj[i] = Rij/denom
                end
            end
            monomial = prod(vars.^j)
            c_k = c_k .- bj .* monomial
        end
        
        c_k_inv = inverse_map(c_k)
        
        C_map = map_composition(C_map, c_k)
        F_k = map_composition(c_k_inv, map_composition(F_k, c_k))
    end

    C_map_inv = inverse_map(C_map)

    # Time map in normal coord.
    T_k = evaluate(T_map .+ 0.0im, C_map)

    println("Computed normal form in $(time() - t0) sec.")

    # compute lambda = F_k[3] / c3 and substitute for action coords.
    t0 = time()
    F_loe = zero_var .* zeros(5)
    T_loe = t_ref + zero_var

    if type === 0
        F_loe = F_k
        T_loe = T_k
    elseif type === 1
        lambda_map = zero_var
        for k in 1:ORDER
            for j in phase_space.coeff_table[k+1]  # j == multi index
                # Transform z z_bar = I
                new_j = copy(j)
                if j[3] == j[4]
                    new_j[4] = 0
                    monomial = prod(vars.^new_j)
                    coef = getcoeff(F_k[1], j)
                    F_loe[1] = F_loe[1] .+ real(coef) .* monomial
                    coef = getcoeff(F_k[2], j)
                    F_loe[2] = F_loe[2] .+ real(coef) .* monomial
                    coef = getcoeff(T_k, j)
                    T_loe = T_loe .+ coef .* monomial
                end

                # Compute lambda
                new_j = copy(j)
                coef = getcoeff(F_k[3], j)
                if j[3] > 0
                    new_j[3] -= 1
                end
                if new_j[3] == new_j[4]
                    new_j[4] = 0
                    monomial = prod(vars.^new_j)
                    lambda_map = lambda_map .+ coef .* monomial
                end
            end
        end

        # Twist map 
        w = real(log(lambda_map) ./ 1im)

        F_loe[3] = c3
        F_loe[4] = c4 + w
        F_loe[5] = dJC
    else
        lambda_map1 = zero_var
        lambda_map2 = zero_var
        for k in 1:ORDER
            for j in phase_space.coeff_table[k+1]  # j == multi index
                # Compute lambda 2
                new_j = copy(j)
                coef1 = getcoeff(F_k[1], j)
                if j[1] > 0
                    new_j[1] -= 1
                end
                if new_j[1] == new_j[2]
                    new_j[2] = 0
                    monomial = prod(vars.^new_j)
                    lambda_map1 = lambda_map1 .+ coef1 .* monomial
                end

                # Compute lambda 2
                new_j = copy(j)
                coef2 = getcoeff(F_k[3], j)
                if j[3] > 0
                    new_j[3] -= 1
                end
                if new_j[3] == new_j[4]
                    new_j[4] = 0
                    monomial = prod(vars.^new_j)
                    lambda_map2 = lambda_map2 .+ coef2 .* monomial
                end
            end
        end

        # Twist map 
        w1 = real(log(lambda_map1) ./ 1im)
        w2 = real(log(lambda_map2) ./ 1im)

        F_loe[1] = c1
        F_loe[2] = c2 + w1
        F_loe[3] = c3
        F_loe[4] = c4 + w2
        F_loe[5] = dJC
    end

    println("Computed LOE in $(time() - t0) sec.")

    nf = NormalForm_PO(x_ref, t_ref, c_ref, 
    phase_space, F_loe, T_loe, F_k, T_map, C_map, C_map_inv, DX_map, eigval_JC, eigvec_JC, 
    rho, type, u_section, H)
    return nf
end


function compute_scaling_factor(orbit_dict, poincare_section, tol; ORDER=10)
    x_ref = orbit_dict["x"]
    t_ref = orbit_dict["t"]
    c_ref = jacobi_const(x_ref)

    # Creating phase space
    phase_space = JetSpace(order=ORDER, variables=[:c1, :c2, :c3, :c4])
    c1, c2, c3, c4 = variables(phase_space)
    vars = [c1, c2, c3, c4]
    num_vars = 4

    # Differentiating forward and backward variables for user
    dx, dz, dvx, dvz = c1, c2, c3, c4  
    zero_var = zero(dx)

    # Dual state vector
    xTN = x_ref .+ [dx, zero_var, dz, dvx, zero_var, dvz]

    # Dual energy and variation of dvy
    Vy_map = dvy_jacobi(xTN, c_ref)
    xTN[5] = x_ref[5] + Vy_map

    # Integrating Jet until Poincaré section
    solTN = taylorinteg(crtbp_eq!, poincare_section, xTN, 0.0, 1.2*t_ref, 25, 1e-13, maxsteps=30000)
    G_map_rv = solTN.xevents[end, :]
    T_map = solTN.tevents[end]

    # Transforming G map to 4 dims in complex variables
    var_idx = [1, 3, 4, 6]
    G_map = [G_map_rv[i] .- constant_term(G_map_rv[i]) for i in var_idx] .+ 0im  # Complexify G

    # Diagonalize variables 
    # Energy is a parameter of the STM
    stm_JC = zeros(4, 4)
    for row in 1:4
        for col in 1:4
            v = zeros(Int, num_vars)
            v[col] = 1
            stm_JC[row, col] = stm_JC[row, col] + getcoeff(G_map[row], v) # order 0
        end
    end

    # eigval order = [s, u, z1, z1_bar]
    eig = eigen(stm_JC)
    type, eigval_idxs = spectrum_type(eig.values)
    eigval = eig.values[eigval_idxs]
    eigvec = eig.vectors[:, eigval_idxs]

    # c --> dx dz dvx dvz
    C_map = eigvec * [c1; c2; c3; c4]

    # dx dz dvx dvz --> c
    C_map_inv = inverse_map(C_map)

    # Transformation into 1st order normal form
    F_k = map_composition(C_map_inv, map_composition(G_map, C_map))

    # Iterative C.o.V
    for k in 2:ORDER
        c_k = copy(vars)
        for j in phase_space.coeff_table[k+1]  # j == multi index
            bj = zeros(ComplexF64, num_vars)
            for i in 1:4
                Rij = getcoeff(F_k[i], j)
                # denom = lambda_i - lambda^j
                # denom = denom_resonance(i, j, eigval, log_eigval)
                denom = denom_resonance_jc(i, j, eigval)
                if abs(denom) > 1e-10
                    bj[i] = Rij/denom
                end
            end
            monomial = prod(vars.^j)
            c_k = c_k .- bj .* monomial
        end
        
        c_k_inv = inverse_map(c_k)
        
        C_map = map_composition(C_map, c_k)
        F_k = map_composition(c_k_inv, map_composition(F_k, c_k))
    end

    C_map_inv = inverse_map(C_map)

    # Time map in normal coord.
    T_k = evaluate(T_map .+ 0.0im, C_map)

    sum_coef_g = zeros(4)
    sum_coef_t = 0.0
    max_coef_g = zeros(4)
    max_coef_t = 0.0
    for j in phase_space.coeff_table[ORDER + 1]  # j == multi index
        for i in 1:4 
            sum_coef_g[i] += abs(getcoeff(F_k[i], j))

            nrm = abs(getcoeff(F_k[i], j))
            if nrm > max_coef_g[i]
                max_coef_g[i] = copy(nrm)
            end
        end
        sum_coef_t += abs(getcoeff(T_k, j))

        nrm = abs(getcoeff(T_k, j))
        if nrm > max_coef_t
            max_coef_t = copy(nrm)
        end
    end

    rho_g = (tol .* (sum_coef_g .^(-1))).^(1.0/ORDER)
    rho_t = (tol .* (sum_coef_t .^(-1))).^(1.0/ORDER)
    return minimum(vcat(rho_g, rho_t))
end


function prop_loe(NF, loe_p, d_phi)
    if NF.spectrum_type === 0
        eigval_JC = NF.eigval
        s1, u1, s2, u2, delta_C, phi = loe_p
        w_s1 = real(log(eigval_JC[2](loe_p[1:5])))  
        w_s2 = real(log(eigval_JC[4](loe_p[1:5])))  
        return [s1*exp(-w_s1 * d_phi / (2*pi));
                u1*exp(w_s1 * d_phi / (2*pi));
                s2*exp(-w_s2 * d_phi / (2*pi));
                u2*exp(w_s2 * d_phi / (2*pi));
                delta_C;
                phi + d_phi]
    elseif NF.spectrum_type === 1
        eigval_JC = NF.eigval
        s, u, I, theta, delta_C, phi = loe_p
        w_s = real(log(eigval_JC[2](loe_p[1:5])))  # > 0
        w_c = imag(log(eigval_JC[3](loe_p[1:5])))
        return [s*exp(-w_s * d_phi / (2*pi));
                u*exp(w_s * d_phi / (2*pi));
                I;
                theta + w_c * d_phi / (2*pi);
                delta_C;
                phi + d_phi]
    else
        eigval_JC = NF.eigval
        I1, theta1, I2, theta2, delta_C, phi = loe_p
        w_c1 = imag(log(eigval_JC[1](loe_p[1:5])))
        w_c2 = imag(log(eigval_JC[3](loe_p[1:5])))
        return [I1;
                theta1 + w_c1 * d_phi / (2*pi);
                I2;
                theta2 + w_c2 * d_phi / (2*pi);
                delta_C;
                phi + d_phi]
    end
    
end


function x2loe(NF, x)
    # Event handling
    function y_zero_local(x,t,integrator)
        return -x[2] * sign(t)
    end 
    affect!(integrator) = terminate!(integrator)
    y_zero_cb_local = ContinuousCallback(y_zero_local, affect!, nothing)
    # Propagate to section
    int_time = 2*t_ref
    if x[2] < 0 
        int_time *= -1
    end
    prob = ODEProblem(crtbp_eq!, x, [0.0, int_time], MU) # create the ODE problem
    sol = solve(prob, Vern9(), abstol=1e-14, reltol=1e-14, callback=y_zero_cb_local) # integrate with the callback function
    # Compute diff to reference in Local coordinates
    d_JC = jacobi_const(x) - c_ref
    xi = sol.u[end] - x_ref - NF.DX_map([0.0, 0.0, 0.0, 0.0, d_JC])
    var_ = vcat(xi[[1,3,4,6]], [d_JC])
    dphi = -2*pi * sol.t[end] / NF.T_map(var_)
    # println("\nx2loe: x = $x var_p = $var_ sol.t = $(sol.t[end]) T = $(T_map(var_)) dphi = $dphi\n")
    # Transform into LOE at section
    c_p = NF.C_map_inv(var_)
    loe_p = real([c_p[1], c_p[2], c_p[3] * c_p[4], atan(imag(c_p[3]), real(c_p[3])), c_p[5], 0.0])
    # Propagate LOE from Section back to time t
    loe_t = prop_loe(NF, loe_p, dphi)
    return loe_t
end


function loe2x(NF, loe)
    # Propagate back to section in simple dynamics
    l_ = prop_loe(NF, loe, -loe[6])

    c_p = zeros(5)
    if NF.spectrum_type === 0
        c_p = copy(l_[1:5])
    elseif NF.spectrum_type === 1
        c_p = [l_[1], l_[2], sqrt(l_[3])*exp(1im*l_[4]), sqrt(l_[3])*exp(-1im*l_[4]), l_[5]]
    else
        c_p = [sqrt(l_[1])*exp(1im*l_[2]), sqrt(l_[1])*exp(-1im*l_[2]), sqrt(l_[3])*exp(1im*l_[4]), sqrt(l_[3])*exp(-1im*l_[4]), l_[5]]
    end

    # Transform into local coordinates
    var_ = NF.C_map(c_p)  # [dx, dz, dvx, dvz, dJC]
    dx0 = NF.DX_map(var_)
    t_ = loe[6] * real(NF.T_map(var_)) / (2*pi)
    if abs(t_) < 1e-12
        return real(NF.x_ref .+ dx0)
    end
    
    # Propagate back to time t
    prob = ODEProblem(crtbp_eq!, NF.x_ref .+ dx0, [0.0, t_], MU) # create the ODE problem
    sol = solve(prob, Vern9(), abstol=1e-14, reltol=1e-14) # integrate with the callback function
    return real(sol.u[end][1:6])
end