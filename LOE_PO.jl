using ThreeBodyProblem
using DifferentialEquations
using TaylorIntegration
using LinearAlgebra
using ProgressMeter
using GLMakie


# Constants
MU = 0.01215058560962404
EM_KM = 384400
EM_SECONDS = 27.321661 * 24 * 3600 / (2 * pi)
EM_DAYS = 27.321661 / (2 * pi)


# Normal Form object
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
    """
    Compute Jacobi constant.
    """
    r1 = ((x[1]+MU)^2 + x[2]^2 + x[3]^2) ^ (1/2)
    r2 = ((x[1]-(1-MU))^2 + x[2]^2 + x[3]^2) ^ (1/2)
    return x[1]^2 + x[2]^2 + 2*(1-MU)/r1 + 2*MU/r2 - (x[4]^2 + x[5]^2 + x[6]^2)
end


const M1  = 1 - MU
const M2  = MU
# CR3BP EOM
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
    """
    Compute STM of CR3BP trajectory.
    Returns the STM and the final state of the trajectory.
    """
    x0_aug = vcat(x0, reshape(I(6), 36, 1))
    prob_stm = ODEProblem(CR3BPstm!, x0_aug, [t0, tf], mu) # create the ODE problem
    sol_stm = solve(prob_stm, Vern9(), abstol=tol, reltol=tol) # integrate with the callback function
    xf_aug = sol_stm.u[end]
    xf = xf_aug[1:6]
    stm = reshape(xf_aug[7:42], 6, 6)
    return stm, xf
end


function section_H(u)
    """
    Automatically define transformation between in-section coordinates and phase space.
    u : [p, n] a vector defining Poincaré section, with p a point of the section,
        and n a versor perpendicular to it.
    Returns the matrix H, such that dx = H * xi 
    """
    n = u[4:6] / norm(u[4:6])
    # pick the axis least aligned with n
    a = argmin(abs.(n)) == 1 ? [1.0,0,0] : argmin(abs.(n)) == 2 ? [0,1.0,0] : [0,0,1.0]
    e1 = normalize(cross(n, a))
    e2 = cross(n, e1)
    Z = zeros(3)
    return [e1 e2 Z  Z;
            Z  Z  e1 e2]
end


function generic_section(dx, x, u, t)
    """
    Event function for a generic Poincaré section, defined by the vector u.
    u : [p, n] a vector defining Poincaré section, with p a point of the section,
        and n a versor perpendicular to it.
    """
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
    """
    Function to correct the velocity perpendicular to the section considering the energy level.
    x : state vector in Poincaré section
    C : target Jacobi constant
    u : [p, n] a vector defining Poincaré section, with p a point of the section,
        and n a versor perpendicular to it.
    Returns the variation in perpendicular velocity to reach the terget Jacobi constant.
    """
    # vp_new = sqrt(C + vp^2 - C_new)
    u[4:6] /= norm(u[4:6])  # enforce unity magnitude
    v_p = x[4] * u[4] + x[5] * u[5] + x[6] * u[6]
    dvp_new = sign(v_p) * sqrt(jacobi_const(x) + v_p^2 - C) - v_p
    return dvp_new
end


function map_composition(A, B)
    """
    Wrapper for composing multi-dimension TaylorN variables.
    """
    return [evaluate(a, B) for a in A]
end


function denom_resonance_jc(i, j, eigval)
    """
    Compute denominator of the Normal Form transformation.
    i : index of the map 
    j : multi-index of the polinomial term
    eigval : Vector of eigenvalues of the reference orbit
    Returns the denominator
    """
    log_li = log(eigval[i])
    log_lj = dot(j[1:4], log.(eigval))
    if abs(log_li - log_lj) < 1e-10
        return 0+0im
    else
        return eigval[i] - exp(log_lj)
    end
end


function param_matrix_mult(A, B)
    """
    Wrapper for matrix multiplication with TaylorN variables.
    """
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
    Identifies the spectrum type of a periodic orbit.
    eigval : Vector of eigenvalues of the orbit.
    Returns the spectrum type == {0: s x s; 1: s x c; 2: c x c}, 
    and the order of eigenvalues to be used in the NF computation.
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
    """
    Computes the eigenvalues and eigenvectors of the monodromy matrix as a function of the Jacobi constant.
    stm_JC : The monodromy matrix as a function of the Jacobi constant variation.
    vars : symbols of the Jet used
    ORDER : order of the Jets
    Returns the eigenvalues, and eigenvectors as truncated polynomials of the Jacobi constant variation,
    and the spectrum type of the orbit.
    """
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


function refine_orbit(orbit, u_section)
    """
    Refine orbit initial state in a generic, isoenergetic, Poincaré section with Jet Transport. 
    orbit : [x, T] 7-dimensional vector containing state and period or the orbit
    u_section : [p, n] a vector defining Poincaré section, with p a point of the section,
                and n a versor perpendicular to it.
    Returns a refined state and period of the orbit in the section
    """
    # Integrating until section
    p = (u_section)
    sol = taylorinteg(crtbp_eq!, generic_section, orbit[1:6], 0.0, 1.2*orbit[7], 25, 1e-13, p; maxsteps=30000)
    x_n = sol.xevents[end, :]

    # Creating phase space
    phase_space = JetSpace(order=3, variables=[:c1, :c2, :c3, :c4])
    c1, c2, c3, c4 = variables(phase_space)
    vars = [c1, c2, c3, c4]
    num_vars = 4
    zero_var = zero(c1)

    # Transformation from section into full space
    H = section_H(u_section)  # 6 x 4 matrix

    # Dual state vector
    xi_ = [c1, c2, c3, c4]
    xTN = x_n .+ H * xi_ 

    # Dual energy and variation of dvy
    dvn = generic_dv_jacobi(xTN, jacobi_const(orbit[1:6]), u_section)
    xTN[4:6] .+= dvn .* u_section[4:6] 

    # Integrating Jet until Poincaré section
    p = (u_section)
    solTN = taylorinteg(crtbp_eq!, generic_section, xTN, 0.0, 1.2*orbit[7], 25, 1e-13, p; maxsteps=30000)
    G_map_rv = solTN.xevents[end, :]
    T_map = solTN.tevents[end]
    
    f_ = H' * (G_map_rv - x_n) - xi_   # f_(xi) == 0 
    res_f = [constant_term(f_[i]) for i in 1:4]  # f_(xi) = res_f + f(xi)
    finv = inverse_map(f_ - res_f)  # f(xi) = -res_f ==> finv(-res_f) = \xi
    return xTN(finv(-res_f)), T_map(finv(-res_f))
end


function computeNF_section(orbit, u_section; ORDER=10)
    """
    Compute Normal Form os a periodic orbit in a Poincaré Section.
    orbit : [x, T] 7-dimensional vector containing state and period or the orbit
    u_section : u_section : [p, n] a vector defining Poincaré section, with p a point of the section,
                and n a versor perpendicular to it.
    ORDER : order of the truncated polynomials
    Returns a NormalForm_PO object
    """
    u_section[4:6] /= norm(u_section[4:6])

    t0 = time()
    x_ref, t_ref = refine_orbit(orbit, u_section)
    println("Refined orbit in $(time() - t0) sec.")
    c_ref = jacobi_const(x_ref)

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
    # rho = 9.19682074060983352e-03  # Scaling factor
    t0 = time()
    rho = scaling_factor(eigval_JC, eigvec_JC, G_map, T_map, phase_space, vars, 1e-12; ORDER=ORDER)
    println("Computed scaling factor in $(time() - t0) sec.")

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
        F_loe = real(F_k)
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
        F_loe = real(F_loe)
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
        F_loe = real(F_loe)
    end

    println("Computed LOE in $(time() - t0) sec.")

    nf = NormalForm_PO(x_ref, t_ref, c_ref, 
    phase_space, F_loe, T_loe, F_k, T_map, C_map, C_map_inv, DX_map, eigval_JC, eigvec_JC, 
    rho, type, u_section, H)
    return nf
end


function scaling_factor(eigval, eigvec, G_map, T_map, phase_space, vars, tol; ORDER=10)
    """
    Compute scaling factor for computeNF_section() function.
    """
    # c --> dx dz dvx dvz
    C_map = [eigvec * vars[1:4]; (1+0im)*vars[5]]

    # dx dz dvx dvz --> c
    C_map_inv = inverse_map(C_map)

    # Transformation into 1st order normal form
    F_k = map_composition(C_map_inv, map_composition(G_map, C_map))

    # Ignore energy dependence 
    F_k = map_composition(F_k, vcat(vars[1:4], zero(vars[5])))
    C_map = map_composition(C_map, vcat(vars[1:4], zero(vars[5])))
    C_map_inv = map_composition(C_map_inv, vcat(vars[1:4], zero(vars[5])))
    C_map[5] = (1+0im)*vars[5]
    C_map_inv[5] = (1+0im)*vars[5]

    # Iterative C.o.V
    for k in 2:ORDER
        c_k = copy(vars)
        for j in phase_space.coeff_table[k+1]  # j == multi index
            if j[5] > 0
                continue
            end
            bj = zeros(ComplexF64, 5)
            for i in 1:4
                Rij = getcoeff(F_k[i], j)
                denom = denom_resonance_jc(i, j, eigval([0, 0, 0, 0, 0]))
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
        if j[5] == 0
            sum_coef_t += abs(getcoeff(T_k, j))
        end
        nrm = abs(getcoeff(T_k, j))
        if nrm > max_coef_t
            max_coef_t = copy(nrm)
        end
    end

    rho_g = (tol .* (sum_coef_g .^(-1))).^(1.0/ORDER)
    rho_t = (tol .* (sum_coef_t .^(-1))).^(1.0/ORDER)
    return minimum(vcat(rho_g, rho_t))
end


function prop_loe(NF::NormalForm_PO, loe_p::Vector{Float64}, d_phi::Float64)
    """
    Propagate in simple Local Orbital Elements (LOE) coordinates.
    NF : NormalForm_PO object
    loe_p : Current LOE
    d_phi : Phase angle variable variation
    Returns the final LOE
    """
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


function x2loe(NF::NormalForm_PO, x::Vector{Float64})
    """
    Wrapper transformation from state vector into LOE
    NF : NormalForm_PO object
    x : Current state vector
    Returns corresponding LOE
    """
    # Propagate to section
    int_time = 2*t_ref
    if x[2] < 0 
        int_time *= -1
    end
    p = (NF.u_section)
    sol = taylorinteg(crtbp_eq!, generic_section, x, 0.0, int_time, 25, 1e-13, p; maxsteps=30000)
    x_s = sol.xevents[end, :]
    t_s = sol.tevents[end]
    
    # Compute diff to reference in Local coordinates
    d_JC = jacobi_const(x) - NF.c_ref

    xi_ = [NF.H' * (x_s - NF.x_ref - NF.DX_map([0.0, 0.0, 0.0, 0.0, d_JC])); d_JC]

    # var_ = vcat(xi[[1,3,4,6]], [d_JC])
    dphi = -2*pi * t_s / real(NF.T_map(xi_))
    
    # Transform into LOE at section
    c_p = NF.C_map_inv(xi_)
    
    loe_p = zeros(5)
    if NF.spectrum_type === 0
        loe_p = real(vcat(c_p, 0.0))
    elseif NF.spectrum_type === 1
        loe_p = real([c_p[1], c_p[2], c_p[3] * c_p[4], atan(imag(c_p[3]), real(c_p[3])), c_p[5], 0.0])
    else
        loe_p = real([c_p[1] * c_p[2], atan(imag(c_p[1]), real(c_p[1])), c_p[3] * c_p[4], atan(imag(c_p[3]), real(c_p[3])), c_p[5], 0.0])
    end

    # Propagate LOE from Section back to time t
    loe_t = prop_loe(NF, loe_p, dphi)
    return loe_t
end


function loe2x(NF::NormalForm_PO, loe::Vector{Float64})
    """
    Wrapper transformation from LOE into phase space
    NF : NormalForm_PO object
    loe : Current LOE
    Returns corresponding state vector 
    """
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
    xi_ = NF.C_map(c_p)  # [dx, dz, dvx, dvz, dJC]
    dx0 = NF.DX_map(xi_)
    t_ = loe[6] * real(NF.T_map(xi_)) / (2*pi)
    if abs(t_) < 1e-12
        return real(NF.x_ref .+ dx0)
    end
    
    # Propagate back to time t
    prob = ODEProblem(crtbp_eq!, NF.x_ref .+ dx0, [0.0, t_], MU) # create the ODE problem
    sol = solve(prob, Vern9(), abstol=1e-14, reltol=1e-14) # integrate with the callback function
    return real(sol.u[end][1:6])
end


function plot_invariant_curves(NF::NormalForm_PO)
    """
    Auxiliar function to plot invariant curves associated with the normal form dynamics.
    """
    fig = Figure(size = (900, 800))
    if NF.spectrum_type == 0  # Saddle-Saddle
        ax1 = Axis(fig[1, 1], title="Normal Form Coordinates", xlabel=L"s_1", ylabel=L"u_1")
        idx = argmin(abs.(NF.u_section[4:6]))
        coord = idx == 1 ? L"x" : idx == 2 ? L"y" : L"z"
        coord_dot = idx == 1 ? L"v_x" : idx == 2 ? L"v_y" : L"v_z"
        ax2 = Axis(fig[1, 2], title="Original Coordinates", xlabel=coord, ylabel=coord_dot)
        ax3 = Axis(fig[2, 1], xlabel=L"s_2", ylabel=L"u_2")
        ax4 = Axis(fig[2, 2], xlabel=coord, ylabel=coord_dot)

        us_list = -100.0:5.0:100.0
        inv_scurv = zeros(length(us_list), 6)
        inv_ucurv = zeros(length(us_list), 6)
        inv_curv_err = zeros(length(us_list))
        inv_scurv2 = zeros(length(us_list), 6)
        inv_ucurv2 = zeros(length(us_list), 6)
        inv_curv_err2 = zeros(length(us_list))
        for (k, us) in enumerate(us_list)
            inv_scurv[k, :] = loe2x(NF, [us, 0, 0, 0, 0, 0])
            inv_ucurv[k, :] = loe2x(NF, [0, us, 0, 0, 0, 0])
            xf_loe = loe2x(NF, vcat(real(NF.F_loe([us, 0, 0, 0, 0])), [0.0]))
            p = (NF.u_section)
            sol = taylorinteg(crtbp_eq!, generic_section, inv_scurv[k, :], 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
            xf = sol.xevents[end, :]
            inv_curv_err[k] = norm(xf - xf_loe)

            inv_scurv2[k, :] = loe2x(NF, [0, 0, us, 0, 0, 0])
            inv_ucurv2[k, :] = loe2x(NF, [0, 0, 0, us, 0, 0])
            xf_loe = loe2x(NF, vcat(real(NF.F_loe([0, 0, us, 0, 0])), [0.0]))
            p = (NF.u_section)
            sol = taylorinteg(crtbp_eq!, generic_section, inv_scurv2[k, :], 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
            xf = sol.xevents[end, :]
            inv_curv_err2[k] = norm(xf - xf_loe)
        end
        val1 = findall(inv_curv_err .< 1e-3)
        lines!(ax1, [minimum(us_list[val1]), maximum(us_list[val1])], [0.0, 0.0], color="blue")
        lines!(ax1, [0.0, 0.0], [minimum(us_list[val1]), maximum(us_list[val1])], color="red")
        lines!(ax2, inv_scurv[val1, idx], inv_scurv[val1, idx+3], color="blue")
        lines!(ax2, inv_ucurv[val1, idx], inv_ucurv[val1, idx+3], color="red")
        val2 = findall(inv_curv_err2 .< 1e-3)
        lines!(ax3, [minimum(us_list[val2]), maximum(us_list[val2])], [0.0, 0.0], color="cyan")
        lines!(ax3, [0.0, 0.0], [minimum(us_list[val2]), maximum(us_list[val1])], color="orange")
        lines!(ax4, inv_scurv2[val2, idx], inv_scurv2[val2, idx+3], color="cyan")
        lines!(ax4, inv_ucurv2[val2, idx], inv_ucurv2[val2, idx+3], color="orange")

    elseif NF.spectrum_type == 1  # Saddle-Center
        ax1 = Axis(fig[1, 1], aspect = DataAspect(), title="Normal Form Coordinates", xlabel=L"\sqrt{I} \cos(\theta)", ylabel=L"\sqrt{I} \sin(\theta)")
        idx = argmin(abs.(NF.u_section[4:6])) 
        coord = idx == 1 ? L"x" : idx == 2 ? L"y" : L"z"
        coord_dot = idx == 1 ? L"v_x" : idx == 2 ? L"v_y" : L"v_z"
        ax2 = Axis(fig[1, 2], title="Original Coordinates", xlabel=coord, ylabel=coord_dot)
        ax3 = Axis(fig[2, 1], xlabel=L"s", ylabel=L"u")
        ax4 = Axis(fig[2, 2], xlabel=coord, ylabel=coord_dot)

        sqrtI_list = 5.0:5.0:60
        theta_list = 0.0:pi/50:2*pi+pi/50
        for sqrt_i in sqrtI_list
            inv_curv = zeros(length(theta_list), 6)
            inv_curv_err = zeros(length(theta_list))
            for (k, t) in enumerate(theta_list)
                inv_curv[k, :] = loe2x(NF, [0, 0, sqrt_i^2, t, 0, 0])
                xf_loe = loe2x(NF, vcat(real(NF.F_loe([0, 0, sqrt_i^2, t, 0])), [0.0]))
                p = (NF.u_section)
                sol = taylorinteg(crtbp_eq!, generic_section, inv_curv[k, :], 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
                xf = sol.xevents[end, :]
                inv_curv_err[k] = norm(xf - xf_loe) 
            end
            if (maximum(inv_curv_err) > 1e-3)
                break
            end
            lines!(ax1, sqrt_i.*cos.(theta_list), sqrt_i.*sin.(theta_list), color="black")
            lines!(ax2, inv_curv[:, idx], inv_curv[:, idx+3], color="black")
        end

        us_list = -100.0:5.0:100.0
        inv_scurv = zeros(length(us_list), 6)
        inv_ucurv = zeros(length(us_list), 6)
        inv_curv_err = zeros(length(us_list))
        for (k, us) in enumerate(us_list)
            inv_scurv[k, :] = loe2x(NF, [us, 0, 0, 0, 0, 0])
            inv_ucurv[k, :] = loe2x(NF, [0, us, 0, 0, 0, 0])
            xf_loe = loe2x(NF, vcat(real(NF.F_loe([us, 0, 0, 0, 0])), [0.0]))
            p = (NF.u_section)
            sol = taylorinteg(crtbp_eq!, generic_section, inv_scurv[k, :], 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
            xf = sol.xevents[end, :]
            inv_curv_err[k] = norm(xf - xf_loe)
        end
        val1 = findall(inv_curv_err .< 1e-3)
        lines!(ax3, [minimum(us_list[val1]), maximum(us_list[val1])], [0.0, 0.0], color="blue")
        lines!(ax3, [0.0, 0.0], [minimum(us_list[val1]), maximum(us_list[val1])], color="red")
        lines!(ax4, inv_scurv[val1, idx], inv_scurv[val1, idx+3], color="blue")
        lines!(ax4, inv_ucurv[val1, idx], inv_ucurv[val1, idx+3], color="red")

    else  # Center-Center
        ax1 = Axis(fig[1, 1], aspect = DataAspect(), title="Normal Form Coordinates", xlabel=L"\sqrt{I_1} \cos(\theta_1)", ylabel=L"\sqrt{I_1} \sin(\theta_1)")
        idx = argmin(abs.(NF.u_section[4:6])) 
        coord = idx == 1 ? L"x" : idx == 2 ? L"y" : L"z"
        coord_dot = idx == 1 ? L"v_x" : idx == 2 ? L"v_y" : L"v_z"
        ax2 = Axis(fig[1, 2], title="Original Coordinates", xlabel=coord, ylabel=coord_dot)
        ax3 = Axis(fig[2, 1], aspect = DataAspect(), xlabel=L"\sqrt{I_2} \cos(\theta_2)", ylabel=L"\sqrt{I_2} \sin(\theta_2)")
        ax4 = Axis(fig[2, 2], xlabel=coord, ylabel=coord_dot)

        sqrtI_list = 5.0:5.0:60
        theta_list = 0:pi/50:2*pi+pi/50
        for sqrt_i in sqrtI_list
            inv_curv = zeros(length(theta_list), 6)
            inv_curv2 = zeros(length(theta_list), 6)
            inv_curv_err = zeros(length(theta_list))
            inv_curv_err2 = zeros(length(theta_list))
            for (k, t) in enumerate(theta_list)
                inv_curv[k, :] = loe2x(NF, [sqrt_i^2, t, 0, 0, 0, 0])
                xf_loe = loe2x(NF, vcat(real(NF.F_loe([sqrt_i^2, t, 0, 0, 0])), [0.0]))
                p = (NF.u_section)
                sol = taylorinteg(crtbp_eq!, generic_section, inv_curv[k, :], 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
                xf = sol.xevents[end, :]
                inv_curv_err[k] = norm(xf - xf_loe) 
                
                inv_curv2[k, :] = loe2x(NF, [0, 0, sqrt_i^2, t, 0, 0])
                xf_loe = loe2x(NF, vcat(real(NF.F_loe([0, 0, sqrt_i^2, t, 0])), [0.0]))
                p = (NF.u_section)
                sol = taylorinteg(crtbp_eq!, generic_section, inv_curv2[k, :], 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
                xf = sol.xevents[end, :]
                inv_curv_err2[k] = norm(xf - xf_loe)
            end
            if (maximum(inv_curv_err2) > 1e-2) | (maximum(inv_curv_err) > 1e-3)
                break
            end
            lines!(ax1, sqrt_i.*cos.(theta_list), sqrt_i.*sin.(theta_list), color="black")
            lines!(ax2, inv_curv[:, idx], inv_curv[:, idx+3], color="black")
            lines!(ax3, sqrt_i.*cos.(theta_list), sqrt_i.*sin.(theta_list), color="black")
            lines!(ax4, inv_curv2[:, idx], inv_curv2[:, idx+3], color="black")
        end
    end

    return fig
end


function plot_parameterized_family(NF::NormalForm_PO)
    """
    Auxiliar function to plot the neighboring family with the normal form.
    """
    fig = Figure(size = (900, 400))
    ax = Axis(fig[1, 1], title="Family hodograph", xlabel=L"x_0", ylabel=L"C")
    ax2 = Axis3(fig[1, 2], title="Parameterized Family", aspect = :data, azimuth = -3*pi/4, elevation = 15*pi/180, 
        xlabel = L"x", ylabel = L"y", zlabel = L"z")

    djc_list = -0.01:1e-3:0.01
    xlist = zeros(length(djc_list), 6)
    for (i, djc) in enumerate(djc_list)
        xlist[i, :] = NF.x_ref + NF.DX_map([0, 0, 0, 0, djc])
    end

    djc_show = [-0.01, -0.005, 0.0, 0.005, 0.01]
    xshow = zeros(5, 6)
    for (i, djc) in enumerate(djc_show)
        xshow[i, :] = NF.x_ref + NF.DX_map([0, 0, 0, 0, djc])
    end

    lines!(ax, xlist[:, 1], NF.c_ref .+ djc_list, color="black")
    scatter!(ax, xshow[:, 1], NF.c_ref .+ djc_show, color="blue")

    for djc in djc_show
        p = (NF.u_section)
        sol = taylorinteg(crtbp_eq!, generic_section, loe2x(NF, [0, 0, 0, 0, djc, 0]), 0.0, 1.5*NF.t_ref, 25, 1e-13, p; maxsteps=30000)
        t__ = sol.tevents[end]

        prob = ODEProblem(crtbp_eq!, loe2x(NF, [0, 0, 0, 0, djc, 0]), [0, t__])
        sol = solve(prob, Vern9(), reltol=1e-14, abstol=1e-14)
        lines!(ax2, sol, idxs=(1,2,3), color="blue", linewidth=2)
        
    end
    lines!(ax2, [NF.x_ref[1], NF.x_ref[1]], [NF.x_ref[2], NF.x_ref[2]], [-0.04, 0.04], color="black", linewidth=0)

    return fig
end


function plot_reference_orbit(NF::NormalForm_PO)
    """
    Auxiliar function to plot the reference orbit and the Poincaré section.
    """
    fig = Figure(size = (500, 400))
    ax = Axis3(fig[1, 1], title="Parameterized Family", aspect = :data, azimuth = -3*pi/4, elevation = 15*pi/180, 
        xlabel = L"x", ylabel = L"y", zlabel = L"z")

    # Plot orbit
    prob = ODEProblem(crtbp_eq!, NF.x_ref, [0, NF.t_ref])
    sol = solve(prob, Vern9(), reltol=1e-14, abstol=1e-14)
    lines!(ax, sol, idxs=(1,2,3), color="black", linewidth=3)
    scatter!(ax, NF.x_ref[1], NF.x_ref[2], NF.x_ref[3], color="black")

    # In case of planar families
    lines!(ax, [NF.x_ref[1], NF.x_ref[1]], [NF.x_ref[2], NF.x_ref[2]], [-0.04, 0.04], color="black", linewidth=0)

    # Plot square plane of side 1e-2 representing Poincaré section centered on x_ref 
    n  = NF.u_section[4:6]; n = n / norm(n)
    e1 = NF.H[1:3, 1]                     # in-plane basis (position block of H)
    e2 = NF.H[1:3, 2]

    # center: x_ref projected onto the plane (x_ref is already on it up to roundoff)
    r0 = NF.x_ref[1:3]
    h = 5e-2
    corners = [Point3f(r0 + h * (-e1 - e2)),
               Point3f(r0 + h * ( e1 - e2)),
               Point3f(r0 + h * ( e1 + e2)),
               Point3f(r0 + h * (-e1 + e2))]
    faces = [1 2 3; 1 3 4]
    mesh!(ax, corners, faces; color = (:orange, 0.35), transparency = true)

    # outline of the plane
    outline = push!(copy(corners), corners[1])
    lines!(ax, outline; color = :orange, linewidth = 2)

    return fig
end


function plot_center_manifold(NF::NormalForm_PO, action::Float64; center_num=1)
    """
    Auxiliar function to plot the Center Manifold of a specific action from the normal form.
    """
    if NF.spectrum_type == 0
        println("Orbit has no Center motion.")
        return nothing
    elseif (NF.spectrum_type == 1) & (center_num == 2)
        println("Orbit has only 1 Center motion.")
        center_num = 1
    end

    fig = Figure(size = (500, 400))
    ax = Axis3(fig[1, 1], title="Center Manifold", aspect = :data, azimuth = -3*pi/4, elevation = 15*pi/180, 
    xlabel = L"x", ylabel = L"y", zlabel = L"z")

    # In case of planar families
    lines!(ax, [NF.x_ref[1], NF.x_ref[1]], [NF.x_ref[2], NF.x_ref[2]], [-0.04, 0.04], color="black", linewidth=0)

    
    theta_list = 0:2*pi/20:2*pi
    N_rings = 100
    inv_c = zeros(N_rings, length(theta_list), 6)
    for i in 1:N_rings
        t0 = time()
        for (k, t) in enumerate(theta_list)
            if (NF.spectrum_type == 2) & (center_num == 1)
                inv_c[i, k, :] = loe2x(NF, [action, t, 0, 0, 0, 2*pi*(i-1)/N_rings])
            else
                inv_c[i, k, :] = loe2x(NF, [0, 0, action, t, 0, 2*pi*(i-1)/N_rings])
            end
            if i == N_rings
                if (NF.spectrum_type == 2) & (center_num == 1)
                    inv_c[i, k, :] = loe2x(NF, [action, t, 0, 0, 0, 0])
                else
                    inv_c[i, k, :] = loe2x(NF, [0, 0, action, t, 0, 0])
                end
            end
        end
    end

    color_matrix = fill(:blue, N_rings, length(theta_list))
    surface!(ax, inv_c[:, :, 1], inv_c[:, :, 2], inv_c[:, :, 3], color=color_matrix, alpha=0.4, transparency=true)

    # prob = ODEProblem(crtbp_eq!, x_ref, [0, t_ref])
    prob = ODEProblem(crtbp_eq!, NF.x_ref, [0, NF.t_ref])
    sol = solve(prob, Vern9(), reltol=1e-14, abstol=1e-14)
    lines!(ax, sol, idxs=(1,2,3), color="blue", linewidth=3)
    return fig
end

