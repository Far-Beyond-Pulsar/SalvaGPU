//! GPU-accelerated fluid simulation using WGPU
//!
//! [`GpuFluidSolver`] runs the DFSPH solver of this crate in compute shaders, with the
//! particles kept on the GPU. See `src/gpu/README.md` for what it does and does not support.
//!
//! ```no_run
//! # #[cfg(feature = "dim2")]
//! # async fn example(fluids: &[salva2d::object::Fluid]) -> Result<(), String> {
//! use salva2d::gpu::GpuFluidSolver;
//! use salva2d::math::Vector;
//!
//! let mut solver = GpuFluidSolver::new(10000, 0.025, 2.0).await?;
//! solver.init_from_fluids(fluids);
//! solver.step(0.016, &Vector::new(0.0, -9.81));
//! let particles = solver.read_particles().await?;
//! # Ok(())
//! # }
//! ```

mod buffer;
mod context;
mod particle_data;
mod pipeline;
mod solver;
#[cfg(test)]
mod tests;

pub use buffer::{DeltaBufferManager, ReadbackBuffer};
pub use context::{GpuContext, GpuContextError};
pub use particle_data::{GpuParticle, SimulationParams};
pub use pipeline::GpuPipelines;
pub use solver::GpuFluidSolver;
