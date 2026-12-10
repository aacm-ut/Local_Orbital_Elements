using ThreeBodyProblem
using DifferentialEquations
using LinearAlgebra
using ProgressMeter
using GLMakie
using JLD2

function computeSTM(t0, tf, x0, mu)
    x0_aug = vcat(x0, reshape(I(6), 36, 1))
    prob_stm = ODEProblem(CR3BPstm!, x0_aug, [t0, tf], mu) # create the ODE problem
    sol_stm = solve(prob_stm, Vern9(), abstol=1e-12, reltol=1e-12) # integrate with the callback function
    xf_aug = sol_stm.u[end]
    xf = xf_aug[1:6]
    stm = reshape(xf_aug[7:42], 6, 6)
    return stm, xf
end


function initial_linear_guess(lpoint, mu)
    # Compute Jacobian around Lagrange point
    lpts = computeLpts(mu)
    jac = I(6)
    x_aug = vcat([lpts[lpoint]; zeros(3)], reshape(I(6), 36, 1))
    jac_aug = CR3BPstm(x_aug, mu, 0)
    jac = reshape(jac_aug[7:42], 6, 6)
    eig_val, eig_vec = eigen(jac)

    # Compute periodic solutions of the linear system
    initial_guess = zeros(7, 2)
    for i in 1:6
        if (abs(real(eig_val[i]))<1e-5) & (abs(eig_vec[3, i])<1e-5)
            planar_dir = real(eig_vec[:, i])
            planar_x0 = (1e-4/planar_dir[1]) * planar_dir
            initial_guess[:, 1] = [planar_x0; pi/abs(eig_val[i])]
        end
        if (abs(real(eig_val[i]))<1e-5) & (abs(eig_vec[3, i])>1e-5)
            vert_dir = imag(eig_vec[:, i])
            vert_x0 = (1e-3/vert_dir[3]) * vert_dir
            initial_guess[:, 2] = [vert_x0; pi/abs(2*eig_val[i])]
        end
    end
    
    # Initial direction pointing to closest primary
    if lpoint == 2
        initial_guess[1:6, 1] = -initial_guess[1:6, 1]
    end
    return initial_guess
end


function update_family_direction(x0, period, previous_dir, mu)
    # Compute 6th Floquet mode (family direction) at x0
    monod, _ = computeSTM(0, period, x0, mu)
    e5 = CR3BPdynamics(x0, mu, 0) / norm(CR3BPdynamics(x0, mu, 0))
    e6 = (monod - I(6)) \ e5
    e6 = e6 - e5 * dot(e6, e5) / dot(e5, e5)
    e6 /= norm(e6)
    if dot(e6, previous_dir/norm(previous_dir)) < 0
        e6 *= -1
    end
    return e6
end


function converge_periodic_orbit(x_last, t_n, family_direction, ds, mu, num_arcs=1, max_update_norm=1e-1, closed_orbit_limit=1e-10)
    # Newton-Raphson method to solve a neighbor periodic orbit
    x_last_t = CR3BPdynamics(x_last, mu, 0)
    monod, _ = computeSTM(0, t_n, x_last, mu)
    e5 = x_last_t/norm(x_last_t)
    e6 = family_direction/norm(family_direction)
    temp = monod * e6 - e6  # eps * e5
    cos_sim = dot(temp, e5)/(norm(e5)*norm(temp))
    epsilon = dot(temp, e5) / t_n
    dx0 = ds * family_direction
    
    # Variable vector Q
    q_vec = zeros(num_arcs*6 + 1)
    q_vec[1:6] = x_last + dx0
    q_vec[end] = t_n * (1 - ds * epsilon)
    for k in 1:num_arcs-1
        tk = k * t_n / num_arcs
        stm, xk = computeSTM(0, tk, x_last, mu)
        q_vec[6 * k + 1:6 * (k+1)] = xk + stm * (dx0 - ds * epsilon * tk * e5)
    end

    # Newton-Raphson method
    F = zeros(6 * num_arcs + 2)
    DF = zeros(6 * num_arcs + 2, 6 * num_arcs + 1)
    dq = zeros(6 * num_arcs + 1)
    open_orbit = true
    iteration = 0
    while open_orbit
        iteration += 1
        
        # Continuity
        for k in 1:num_arcs-1
            idx = 6 * k - 5
            xk = q_vec[idx:idx + 5]
            xk_next = q_vec[idx+6:idx+11]
            stm, xk_f = computeSTM(0, q_vec[end]/num_arcs, xk, mu)
            F[idx:idx+5] = xk_f - xk_next
            DF[idx:idx+5, idx:idx+5] = stm
            DF[idx:idx+5, idx+6:idx+11] = -I(6)
            DF[idx:idx+5, end] = CR3BPdynamics(xk_f, mu, 0) / num_arcs
        end

        # Closed trajectory
        xk = q_vec[end-6:end-1]
        xk_next = q_vec[1:6]
        stm, xk_f = computeSTM(0, q_vec[end]/num_arcs, xk, mu)
        F[end-7:end-2] = xk_f - xk_next
        DF[end-7:end-2, end-6:end-1] = stm
        DF[end-7:end-2, 1:6] += -I(6)
        DF[end-7:end-2, end] = CR3BPdynamics(xk_f, mu, 0) / num_arcs

        # Distinct orbit
        F[end-1] = dot(q_vec[1:6] - x_last, x_last_t)
        DF[end-1, 1:6] = x_last_t

        # Pseudo-arclength distance
        F[end] = dot(q_vec[1:6] - x_last, family_direction) - ds
        DF[end, 1:6] = family_direction
        
        open_orbit = any(x -> abs(x) > closed_orbit_limit, F[1:end-2])
        if !open_orbit
            break
        end

        # println("F = $(norm(F[1:end-2]))")
        dq = DF \ (-F)
        if norm(dq) > max_update_norm
            dq *= max_update_norm / norm(dq)
        end
        q_vec += dq
        if (iteration > 100) | (abs(q_vec[end]) < 1e-6)
            println("Integration Diverged! (+100 iterations)")
            return nothing, nothing
        end
    end
    return q_vec[1:6], q_vec[end]
end


function libration_emerging_families(family_type, mu, lpoint, num_orbits, d_arc_multiplier)
    # Compute the libration emerging families of periodic orbits
    orbit_list = zeros(7, num_orbits)
    initial_guess = initial_linear_guess(lpoint, mu)
    family_growth_dir = zeros(6)
    t_n = 0
    lpts = computeLpts(mu)
    x_n = [lpts[lpoint]; zeros(3)]
    if family_type == "Lyapunov"
        family_growth_dir = initial_guess[1:6, 1]
        t_n = initial_guess[7, 1]
    elseif family_type == "Vertical"
        family_growth_dir = initial_guess[1:6, 2]
        t_n = initial_guess[7, 2]
    else
        println("Error: undefined family.")
        return nothing
    end
    d_arc = norm(family_growth_dir)
    family_growth_dir /= norm(family_growth_dir)
    progress_bar = Progress(num_orbits)

    # Continuation
    for i in 1:num_orbits
        x_n = x_n + d_arc * family_growth_dir
        rel_vx = 1
        iteration = 0 
        
        # Newton-Rapshon method
        while rel_vx > 1e-8
            iteration += 1
            if iteration > 20
                println("Continuation diverged")
                return orbit_list
            end
            stm, xf = computeSTM(0, t_n, x_n, mu)
            A = hcat(stm, CR3BPdynamics(xf, mu, 0))
            b = -xf
            rel_vx = abs(xf[4]/norm([xf[5:6]]))
            if family_type == "Vertical"
                dx = A[2:4,[1,5,7]] \ b[2:4]
                x_n[1] += dx[1]
                x_n[5] += dx[2]
                t_n += dx[3]
            else  # Lyapunov
                a_temp = A[[2,4],[5,7]]
                b_temp = b[[2,4]]
                dx = a_temp \ b_temp
                x_n[5] += dx[1]
                t_n += dx[2]
            end
        end
        
        # Correct the period
        orbit_list[:, i] = [x_n; 2 * t_n]
        if family_type == "Vertical"  # Correct period of Vertical family
            orbit_list[7, i] *= 2
        end

        # Grow step size
        if i == 5
            d_arc *= d_arc_multiplier
        end
        if i > 1
            family_growth_dir = update_family_direction(orbit_list[1:6, i], orbit_list[7, i], family_growth_dir, mu)
        end
        next!(progress_bar)
    end
    return orbit_list
end

function l45_emerging_families(family_type, mu, lpoint, num_orbits, d_arc_multiplier)
    # Compute the libration emerging families of periodic orbits
    orbit_list = zeros(7, num_orbits)
    initial_guess = initial_linear_guess(lpoint, mu)
    family_growth_dir = zeros(6)
    t_n = 0
    lpts = computeLpts(mu)
    x_n = [lpts[lpoint]; zeros(3)]
    if family_type == "Planar"
        family_growth_dir = initial_guess[1:6, 1]
        t_n = 2 * initial_guess[7, 1]
    elseif family_type == "Vertical"
        family_growth_dir = initial_guess[1:6, 2]
        t_n = 2 * initial_guess[7, 2]
    else
        println("Error: undefined family.")
        return nothing
    end
    d_arc = norm(family_growth_dir)
    family_growth_dir /= norm(family_growth_dir)
    progress_bar = Progress(num_orbits)

    # Continuation
    for i in 1:num_orbits
        x_n = x_n + d_arc * family_growth_dir
        rel_vx = 1
        iteration = 0 
        
        # Newton-Rapshon method
        A = zeros(6, 7)
        b = ones(6)
        row_idxs = [0]
        col_idxs = [0]
        sym = I(6)
        if family_type == "Vertical"
            row_idxs = [1,2,4,5,6]
            col_idxs = [1,2,4,5,7]
            sym = Diagonal([1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
        else
            row_idxs = [1,4,5]
            col_idxs = [4,5,7]
        end
        while norm(b[row_idxs]) > 1e-12
            iteration += 1
            if iteration > 20
                println("Continuation diverged")
                return orbit_list
            end
            stm, xf = computeSTM(0, t_n, x_n, mu)
            A = hcat(stm - sym, CR3BPdynamics(xf, mu, 0))
            b = -xf + sym*x_n
            dx = A[row_idxs, col_idxs] \ b[row_idxs]
            x_n[col_idxs[1:end-1]] += dx[1:end-1]
            t_n += dx[end]
        end
        
        # Correct the period
        orbit_list[:, i] = [x_n; t_n]
        if family_type == "Vertical"  # Correct period of Vertical family
            orbit_list[7, i] *= 2
        end

        # Grow step size
        if i == 5
            d_arc *= d_arc_multiplier
        end
        if i > 1
            family_growth_dir = update_family_direction(orbit_list[1:6, i], orbit_list[7, i], family_growth_dir, mu)
        end
        next!(progress_bar)
    end
    return orbit_list
end


function primary_emerging_families(ds, mu, num_orbits; dir=1, max_update_norm=1e-2)
    # Compute the primary emerging families of periodic orbits
    orbit_list = zeros(7, num_orbits)
    
    vy0 = dir * sqrt(mu/1e-2)
    vy1 = dir * sqrt(mu/(1e-2+ds))
    T0 = 2pi * 1e-2 / abs(vy0)

    initial_guess = [(1-mu+1e-2); 0.0; 0.0; 0.0; vy0; 0.0; T0;]
    family_growth_dir = [ds; 0.0; 0.0; 0.0; vy1-vy0; 0.0;]
    t_n = initial_guess[7]
    x_n = initial_guess[1:6]
    
    d_arc = norm(family_growth_dir)
    family_growth_dir /= norm(family_growth_dir)
    progress_bar = Progress(num_orbits)

    # Continuation
    for i in 1:num_orbits
        iteration = 0 
        
        # Newton-Rapshon method
        A = zeros(6, 7)
        b = ones(6)
        row_idxs = [2, 4]  # enforce yf and vxf = 0
        col_idxs = [5, 7]  # correct vy and period
        while norm(b[row_idxs]) > 1e-8
            iteration += 1
            if iteration > 20
                println("Continuation diverged")
                return orbit_list
            end
            stm, xf = computeSTM(0, t_n, x_n, mu)
            A = hcat(stm - I(6), CR3BPdynamics(xf, mu, 0))
            b = -xf + x_n
            if norm(b) > 1.5
                println("Continuation diverged")
                return orbit_list
            end
            dx = A[row_idxs, col_idxs] \ b[row_idxs]
            if norm(dx) > max_update_norm
                dx *= max_update_norm / norm(dx)
            end
            x_n[col_idxs[1:end-1]] += dx[1:end-1]
            t_n += dx[end]
        end
        
        # Correct the period
        orbit_list[:, i] = [x_n; t_n]
        
        println("corrected $t_n $x_n")

        # Grow step size
        dt_ = 0.0
        if i > 1
            # family_growth_dir = update_family_direction(orbit_list[1:6, i], orbit_list[7, i], family_growth_dir, mu)
            # family_growth_dir = orbit_list[1:6, i] -  orbit_list[1:6, i-1]
            # family_growth_dir /= norm(family_growth_dir)
            r = norm(orbit_list[1:3, i]-[1-MU, 0.0, 0.0])
            family_growth_dir = [ds, 0.0, 0.0, 0.0, -0.5*ds*dir*sqrt(mu/r^3), 0.0]
            dt_ = ds * dir * 3 * pi * sqrt(r/mu)
            dt_ /= norm(family_growth_dir)
            family_growth_dir /= norm(family_growth_dir)
            # dt_ = orbit_list[7, i] - orbit_list[7, i-1]
        end
        next!(progress_bar)

        x_n = x_n + d_arc * family_growth_dir
        t_n = t_n + d_arc * dt_
        println("predicted $t_n $x_n")
    end
    return orbit_list
end


function continue_family(orbit_list, num_orbits, mu, ds=nothing, n_arcs=1, max_update_norm=1e-2, closed_orbit_limit=1e-10)
    # Continue computation of an existing family
    x_n = orbit_list[1:6, end]
    t_n = orbit_list[7, end]
    
    family_direction = update_family_direction(x_n, t_n, x_n - orbit_list[1:6, end-1], mu)
    if ds === nothing
        ds = dot(x_n - orbit_list[1:6, end-1], family_direction)
    end
    
    # Continuation
    progress_bar = Progress(num_orbits)
    for i in 1:num_orbits
        x_n, t_n = converge_periodic_orbit(x_n, t_n, family_direction, ds, mu, n_arcs, max_update_norm, closed_orbit_limit)
        if x_n === nothing
            return orbit_list
        end
        orbit_list = hcat(orbit_list, [x_n; t_n])
        family_direction = update_family_direction(orbit_list[1:6, end], orbit_list[7, end], family_direction, mu)
        next!(progress_bar)
    end
    return orbit_list
end


function brouke_bif(orbit, mu)
    # Compute alpha and beta values of Broucke's diagram
    monod, _ = computeSTM(0, orbit[7], orbit[1:6], mu)
    alpha = 2 - tr(monod)
    beta = 0.5 * (alpha^2 + 2 - tr(monod * monod))
    # Compute functions of bifurcations
    functions = [beta + 2 * alpha + 2;  # Tangent
               beta - 2 * alpha + 2;  # Period Doubling
               beta - alpha - 1;  # Period Tripling
               beta - 2;  # Period Quadrupling
               beta - 0.25 * alpha^2 - 2;]  # Sec-Hopf
    return alpha, beta, functions
end


function detect_bifurcations(orbit_list, mu)
    # Detect all bifurcations and output their initial seed
    num_orbits = size(orbit_list)[2]
    alpha = zeros(num_orbits)
    beta = zeros(num_orbits)
    bif_functions = zeros(5, num_orbits)
    bif_count = 0
    bif_type = ["Tangent", "Period Doubling", "Period Tripling", "Period Quadrupling", "Secondary Hopf"]
    bifurcation_seed = Float64[]
    for i in 1:num_orbits
        alpha[i], beta[i], bif_functions[:, i] = brouke_bif(orbit_list[:, i], mu)
        if i > 1
            detection = bif_functions[:, i] .* bif_functions[:, i-1]
            if any(x -> x < 0, detection)  # bifurcation occured
                idx = findfirst(x -> x < 0, detection)
                println("$(bif_type[idx]) bifurcation detected.")
                bif_count += 1
                append!(bifurcation_seed, vcat(orbit_list[:, i-1:i], [idx 0]))
            end
        end
    end
    return reshape(bifurcation_seed, 8, 2*bif_count)
end


function bifurcation_direction(x0, period, family_dir, bif_type, mu)
    # Compute bifurcating family growth direction
    monod, _ = computeSTM(0, period, x0, mu)
    eig_val, eig_vec = eigen(monod)
    e5 = CR3BPdynamics(x0, mu, 0) / norm(CR3BPdynamics(x0, mu, 0))
    dir = zeros(6)
    if bif_type == 1  # Tangent
        # Obtaing eigenvectors from non-trivial unitary eigenvalues
        dotp = vec(e5' * eig_vec)
        triv_1 = argmax(abs.(dotp))
        triv_2 = argmin(abs.(eig_val.-(1/eig_val[triv_1])))
        sorted_idx = sortperm(eig_val, by = x -> abs(x - 1))
        bif_idx = setdiff(sorted_idx[1:4], [triv_1, triv_2])  # indexes of bifurcation eigvals
        valid_vec = copy(eig_vec[:, bif_idx])
        dir = vec(real(valid_vec[:, 1]))
    elseif bif_type == 2  # Period Doubling
        # Obtaing eigenvectors from -1 eigenvalues
        sorted_idx = sortperm(eig_val, by = x -> abs(x + 1))
        bif_idx = sorted_idx[1:2]
        valid_vec = copy(eig_vec[:, bif_idx])
        dir = vec(real(valid_vec[:, 1]))
    elseif bif_type == 3  # Period Tripling
        # Obtaing eigenvector from exp(2*pi*j/3) eigenvalue
        sorted_idx = sortperm(eig_val, by = x -> abs(x - 0.5*(-1 + sqrt(3)*1im)))
        bif_idx = sorted_idx[1]
        valid_vec = copy(eig_vec[:, bif_idx])
        dir = vec(real(valid_vec[:, 1]))
    elseif bif_type == 4  # Period Quadrupling
        # Obtaing eigenvector from exp(pi*j/2) eigenvalue
        sorted_idx = sortperm(eig_val, by = x -> abs(x - 1im))
        bif_idx = sorted_idx[1]
        valid_vec = copy(eig_vec[:, bif_idx])
        dir = vec(real(valid_vec[:, 1]))
    else
        println("Invalid bifurcation")
        return nothing
    end
    return dir/norm(dir)
end


function bifurcating_family(bif_seed, num_orbits, ds, mu, pos_dir=1, n_arcs=1, max_update_refine=1e-2, closed_orbit_limit=1e-10)
    # Compute new family from a bifurcation
    idx = Int(bif_seed[8, 1])
    old_family_dir = update_family_direction(bif_seed[1:6, 1], bif_seed[7, 1], bif_seed[1:6, 2] - bif_seed[1:6, 1], mu)
    
    # Refine the bifurcating orbit
    a0, b0, f0 = brouke_bif(bif_seed[1:7, 1], mu)
    a1, b1, f1 = brouke_bif(bif_seed[1:7, 2], mu)
    dist_factor = abs(f0[idx]) / (abs(f0[idx]) + abs(f1[idx]))  # relative distance of bifurcation to orbit zero
    ds_bif = dist_factor * norm(bif_seed[1:6, 2] - bif_seed[1:6, 1])
    println("ds_bif = $ds_bif\ndist_factor = $dist_factor\nold_family_dir = $old_family_dir")
    
    x_n = copy(bif_seed[1:6, 1])
    t_n = copy(bif_seed[7, 1])
    target_dist = 1e10
    iteration = 0
    while abs(target_dist) > 1e-3
        iteration += 1
        x_n, t_n = converge_periodic_orbit(bif_seed[1:6, 1], bif_seed[7, 1], old_family_dir, ds_bif, mu, n_arcs, max_update_refine)
        if (x_n === nothing) | (iteration > 20)
            println("x_n = $x_n\niteration = $iteration\ntarget_dist = $target_dist")
            return nothing
        end
        a, b, fun = brouke_bif(vcat(x_n, t_n), mu)
        target_dist = copy(fun[idx])
        dist_factor = dist_factor * abs(f0[idx]) / abs(target_dist - f0[idx])
        ds_bif = dist_factor * norm(bif_seed[1:6, 2] - bif_seed[1:6, 1])
    end
    family_direction = pos_dir * bifurcation_direction(x_n, t_n, old_family_dir, idx, mu)
    println("Bifurcating  Direction = $family_direction")
    if idx > 1
        println("Correcting period multiplier. x_n = $x_n")
        x_n, t_n = converge_periodic_orbit(x_n, t_n * idx, old_family_dir, 0, mu, n_arcs, 1e-4, closed_orbit_limit)
        println("x_n = $x_n\nt_n = $t_n")
    end

    # Continuation
    # t_n *= idx
    orbit_list = zeros(7, num_orbits)
    progress_bar = Progress(num_orbits)
    for i in 1:num_orbits
        x_n, t_n = converge_periodic_orbit(x_n, t_n, family_direction, ds, mu, n_arcs, max_update_refine, closed_orbit_limit)
        if x_n === nothing
            println("Continuation diverged")
            return orbit_list
        end
        orbit_list[:, i] = [x_n; t_n]
        family_direction = update_family_direction(orbit_list[1:6, i], orbit_list[7, i], family_direction, mu)
        next!(progress_bar)
    end
    return orbit_list
end


function manifold(orbit, num_points, dist)
    monod, _ = computeSTM(0.0, orbit[7], orbit[1:6], mu)
    eig_val, eig_vec = eig(monod)
    u_idx = argmax(abs.(real.(eig_val)))
    u_val = real(eig_val[u_idx])
    s_idx = argmin(abs.(real.(eig_val) .- 1/u_val))
    u_vec = real(eig_vec[:, u_idx])
    s_vec = real(eig_vec[:, s_idx])

    xt = copy(orbit[1:6])
    ut = copy(u_vec)
    st = copy(s_vec)
    u_p = zeros(6, num_points)
    u_m = zeros(6, num_points)
    s_p = zeros(6, num_points)
    s_m = zeros(6, num_points)
    monod_comp = I(6)
    for i in 1:num_points
        stm, xi = computeSTM(0.0, orbit[7]/num_points, xt, mu)
        monod_comp = stm * monod_comp
        ut = stm * ut
        ut /= norm(ut)
        st = stm * st
        st /= norm(st)
        u_p[:, i] = xi + dist * ut
        u_m[:, i] = xi - dist * ut
        s_p[:, i] = xi + dist * st
        s_m[:, i] = xi - dist * st
        xt = copy(xi)
    end
        
    manifold = Dict(
        "u_p" => u_p,
        "u_m" => u_m,
        "s_p" => s_p,
        "s_m" => s_m,
    )
    return manifold
end