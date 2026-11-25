import numpy as np
import matplotlib.pyplot as plt

class ref_traj:
    def __init__(self, s, tau_f, h_aim, gamma_glide = np.deg2rad(3)):
        self.gamma_glide = gamma_glide
        self.s = s
        self.tau_f = tau_f
        self.h_aim = h_aim
        
    @property
    def glide(self):
        return self.s * self.gamma_glide
    
    @property
    def href_dot(self, href):
        return -(href - self.h_aim) / self.tau_f
    
    def ref_spatial(self, h, v):
        
