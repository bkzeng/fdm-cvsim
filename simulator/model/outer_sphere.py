import numpy as np
from ..mesh import exponential_grid, uniform_grid

R_CONST = 8.314  # J/(mol*K)
F_CONST = 96485  # C/mol
TEMP = 298.15  # K，25 °C

class OuterSphere:
    def __init__(self, waveform, k0, alpha, E0, n, D_ox, D_red, c_ox, c_red, C_dl):
        self.waveform = waveform
        self.k0 = k0
        self.alpha = alpha
        self.E0 = E0
        self.n = n
        self.D_ox = D_ox
        self.D_red = D_red
        self.c_ox = c_ox
        self.c_red = c_red
        self.C_dl = C_dl

    def diffusion_matrix(self):
        return np.array([[self.D_ox, 0.0], [0.0, self.D_red]])

    def rate_constants(self, potential):
        reduction = np.exp(-self.alpha * self.n * F_CONST * (potential - self.E0) / (R_CONST * TEMP))
        oxidation = np.exp((1 - self.alpha) * self.n * F_CONST * (potential - self.E0) / (R_CONST * TEMP))
        return self.k0 * reduction, self.k0 * oxidation

    def interfacial_reaction_rate_coefficient_matrix(self, potential):
        reduction, oxidation = self.rate_constants(potential)
        return np.outer([1.0, -1.0], [reduction, -oxidation])

    def butler_volmer(self, potential, concentration_surface):
        reaction_flux = self.interfacial_reaction_rate_coefficient_matrix(potential) @ concentration_surface
        return -self.n * F_CONST * reaction_flux[0]

