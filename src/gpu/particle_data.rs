//! GPU-compatible particle data structures

use bytemuck::{Pod, Zeroable};

/// One particle as stored on the GPU (vectors are padded to four components; z is 0 in 2D).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuParticle {
    /// World-space position.
    pub position: [f32; 4],
    /// Velocity.
    pub velocity: [f32; 4],
    /// Accumulated acceleration.
    pub acceleration: [f32; 4],
    /// Velocity change not yet applied to the velocity (carried to the next step).
    pub velocity_change: [f32; 4],
    /// Density, alpha (DFSPH stiffness), mass, rest density.
    pub physics: [f32; 4],
    /// Solver scratch: divergence or predicted density, error, fluid index, neighbour count.
    pub solve: [f32; 4],
}

/// Settings of the simulation that a caller may change.
#[derive(Copy, Clone, Debug)]
pub struct SimulationParams {
    /// Coefficient of `ArtificialViscosity` between particles of one fluid. 0 disables it.
    pub viscosity: f32,
    /// Linear part of the artificial viscosity.
    pub viscosity_alpha: f32,
    /// Quadratic part of the artificial viscosity.
    pub viscosity_beta: f32,
    /// Speed of sound used by the artificial viscosity.
    pub speed_of_sound: f32,
    /// Maximum average density error (0.05 = 5%).
    pub max_density_error: f32,
    /// Maximum divergence error, as in `DFSPHSolver::max_divergence_error`.
    pub max_divergence_error: f32,
    /// Maximum number of pressure iterations.
    pub max_pressure_iter: u32,
    /// Maximum number of divergence iterations.
    pub max_divergence_iter: u32,
}

impl Default for SimulationParams {
    fn default() -> Self {
        Self {
            viscosity: 0.0,
            viscosity_alpha: 1.0,
            viscosity_beta: 0.0,
            speed_of_sound: 10.0,
            max_density_error: 0.05,
            max_divergence_error: 0.1,
            max_pressure_iter: 50,
            max_divergence_iter: 50,
        }
    }
}

/// The uniform block of `shaders/dfsph.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct ShaderParams {
    pub gravity: [f32; 4],
    pub dt: f32,
    pub inv_dt: f32,
    pub prev_inv_dt: f32,
    pub h: f32,
    pub num_particles: u32,
    pub table_size: u32,
    pub dim: u32,
    pub min_neighbors: u32,
    pub kernel_norm: f32,
    pub viscosity: f32,
    pub speed_of_sound: f32,
    pub viscosity_alpha: f32,
    pub viscosity_beta: f32,
    pub max_density_error: f32,
    pub max_divergence_error: f32,
    pub _padding: u32,
}
