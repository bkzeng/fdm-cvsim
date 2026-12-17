from functools import lru_cache

import numpy as np
from .model.edl import edl_current
from .model.outer_sphere import F_CONST, OuterSphere
from .solver import solver, _DiffusionSolver, _backsolve
from .assembly import (
    concentration_matrix,
    coefficient_matrix,
    boundary_matrix,
    big_matrix_init,
    big_matrix_refresh,
    rhs_assemble,
)

def faraday_sim(model, grid, dt):
    # 仅对内置模型使用 BV 专用公式，保留子类自定义边界条件。
    if type(model) is OuterSphere and len(grid) >= 4:
        grid = np.asarray(grid, dtype=np.float64)
        diffusion = _cached_diffusion(grid.tobytes(), dt, model.D_ox, model.D_red)
        if diffusion.factors is not None:
            return _outer_sphere_faraday(model, grid, dt, diffusion)
    return _generic_faraday(model, grid, dt)


def _generic_faraday(model, grid, dt):
    time_array = np.arange(len(model.waveform)) * dt
    faraday_current = np.zeros(len(model.waveform))
    
    init_boundary = np.array([model.c_ox, model.c_red])
    coefficient, surface_coefficient = coefficient_matrix(model.diffusion_matrix(), grid, dt)

    concentration = concentration_matrix(init_boundary, grid)

    big_matrix = big_matrix_init(coefficient, surface_coefficient)
    big_matrix = big_matrix_refresh(
        big_matrix, 
        surface_coefficient, 
        boundary_matrix(
            model.interfacial_reaction_rate_coefficient_matrix(model.waveform[0]), 
            grid[1]-grid[0], 
            dt
        )
    )

    for t in range(1, len(model.waveform)):
        flux = boundary_matrix(
            model.interfacial_reaction_rate_coefficient_matrix(model.waveform[t]), 
            grid[1]-grid[0], 
            dt
        )
        big_matrix = big_matrix_refresh(big_matrix, surface_coefficient, flux)
        rhs = rhs_assemble(concentration, init_boundary)
        
        solution = solver(big_matrix, rhs)
        concentration = solution.reshape(len(grid), 2)
        faraday_current[t] = model.butler_volmer(model.waveform[t], concentration[0, :])

    return time_array, faraday_current

def edl_sim(model, dt):
    return edl_current(model, dt)

def current_sim(model, grid, dt):
    time_array, faraday_current = faraday_sim(model, grid, dt)
    edl_current = edl_sim(model, dt)
    return time_array, faraday_current + edl_current


@lru_cache(maxsize=1)
def _cached_diffusion(grid_bytes, dt, D_ox, D_red):
    # 网格按节点值缓存，原位修改网格时也会重新分解。
    grid = np.frombuffer(grid_bytes, dtype=np.float64)
    return diffusion_solver(grid, dt, D_ox, D_red)


def diffusion_solver(grid, dt, D_ox, D_red):
    if len(grid) < 4:
        return None
    diffusion_matrix = np.diag([D_ox, D_red])
    coefficient, surface_coefficient = coefficient_matrix(diffusion_matrix, grid, dt)
    big_matrix = big_matrix_init(coefficient, surface_coefficient)
    return _DiffusionSolver(big_matrix)


def outer_sphere_sim(model, grid, dt, diffusion):
    if diffusion is None or diffusion.factors is None or type(model) is not OuterSphere:
        return current_sim(model, grid, dt)
    time_array, faraday_current = _outer_sphere_faraday(model, grid, dt, diffusion)
    return time_array, faraday_current + edl_sim(model, dt)


def _outer_sphere_faraday(model, grid, dt, diffusion):
    time_array = np.arange(len(model.waveform)) * dt
    faraday_current = np.zeros(len(time_array))
    k_red, k_ox = model.rate_constants(np.asarray(model.waveform))

    # 反演时只复用扩散矩阵的分解，每条曲线都从本体浓度开始。
    surface_ox, surface_red = model.c_ox, model.c_red
    c_ox = np.full(len(grid) - 1, model.c_ox, dtype=float)
    c_red = np.full(len(grid) - 1, model.c_red, dtype=float)

    factor_ox, factor_red = diffusion.factors
    coupling_ox, coupling_red = diffusion.coupling
    response_ox, response_red = diffusion.response
    a_ox, a_red = diffusion.matrix[2, :2] - diffusion.correction
    dx0 = grid[1] - grid[0]
    scale = 2 * dt / dx0

    for step in range(1, len(time_array)):
        # 消去节点 1 到 N 的浓度，得到表面方程右端项。
        c_ox = _backsolve(factor_ox, c_ox)
        c_red = _backsolve(factor_red, c_red)
        rhs_ox = surface_ox - coupling_ox * c_ox[0]
        rhs_red = surface_red - coupling_red * c_red[0]

        # (a_ox + reduction) * surface_ox - oxidation * surface_red = rhs_ox
        # -reduction * surface_ox + (a_red + oxidation) * surface_red = rhs_red
        reduction = scale * k_red[step]
        oxidation = scale * k_ox[step]
        det = a_ox * a_red + a_ox * oxidation + a_red * reduction
        surface_ox = ((a_red + oxidation) * rhs_ox + oxidation * rhs_red) / det
        surface_red = (reduction * rhs_ox + (a_ox + reduction) * rhs_red) / det

        # 回代求各节点浓度，再由表面净还原通量计算法拉第电流。
        c_ox -= response_ox * surface_ox
        c_red -= response_red * surface_red
        reaction_flux = k_red[step] * surface_ox - k_ox[step] * surface_red
        faraday_current[step] = -model.n * F_CONST * reaction_flux

    return time_array, faraday_current
