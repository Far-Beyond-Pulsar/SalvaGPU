//! GPU-accelerated fluid solver

use crate::gpu::{
    buffer::DeltaBufferManager,
    context::GpuContext,
    particle_data::{GpuParticle, ShaderParams, SimulationParams},
    pipeline::GpuPipelines,
};
use crate::math::{Real, Vector};
use crate::object::Fluid;
use std::mem::size_of;
use wgpu::{BufferUsages, CommandEncoderDescriptor, ComputePipeline};

const PARTICLE_USAGE: BufferUsages = BufferUsages::STORAGE.union(BufferUsages::COPY_SRC);
/// Particles summed by one invocation of `sum_errors`.
const BLOCK: u32 = 256;

/// DFSPH for fluid particles with all particle data resident on the GPU.
///
/// It computes what `LiquidWorld` with a `DFSPHSolver<CubicSplineKernel, CubicSplineKernel>`
/// computes for fluids alone. Boundaries, coupling, interaction groups and the forces other
/// than gravity and artificial viscosity are not supported.
pub struct GpuFluidSolver {
    context: GpuContext,
    pipelines: GpuPipelines,
    particles: DeltaBufferManager<GpuParticle>,
    params_buffer: wgpu::Buffer,
    state_buffer: wgpu::Buffer,
    head_buffer: wgpu::Buffer,
    next_buffer: wgpu::Buffer,
    partial_buffer: wgpu::Buffer,
    /// Settings, read at every step.
    pub params: SimulationParams,
    num_particles: usize,
    table_size: u32,
    particle_radius: Real,
    h: Real,
    prev_inv_dt: Real,
}

fn storage(context: &GpuContext, label: &str, words: usize) -> wgpu::Buffer {
    context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words.max(4) * size_of::<u32>()) as u64,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

impl GpuFluidSolver {
    /// Creates a solver on the default high-performance adapter.
    ///
    /// The kernel radius is `particle_radius * smoothing_factor * 2.0`, as in `LiquidWorld::new`.
    pub async fn new(
        initial_capacity: usize,
        particle_radius: Real,
        smoothing_factor: Real,
    ) -> Result<Self, String> {
        let context = GpuContext::new().await.map_err(|e| e.to_string())?;
        Ok(Self::with_context(
            context,
            initial_capacity,
            particle_radius,
            smoothing_factor,
        ))
    }

    /// Creates a solver on an existing device.
    pub fn with_context(
        context: GpuContext,
        initial_capacity: usize,
        particle_radius: Real,
        smoothing_factor: Real,
    ) -> Self {
        let capacity = initial_capacity.max(1);
        let pipelines = GpuPipelines::new(&context.device);
        let particles = DeltaBufferManager::new(
            &context.device,
            capacity,
            PARTICLE_USAGE,
            "Salva particles",
        );
        let params_buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Salva params"),
            size: size_of::<ShaderParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state_buffer = storage(&context, "Salva solver state", 4);
        let table_size = (2 * capacity as u32).next_power_of_two();
        let head_buffer = storage(&context, "Salva grid heads", table_size as usize);
        let next_buffer = storage(&context, "Salva grid links", capacity);
        let partial_buffer = storage(
            &context,
            "Salva error sums",
            capacity.div_ceil(BLOCK as usize),
        );

        Self {
            context,
            pipelines,
            particles,
            params_buffer,
            state_buffer,
            head_buffer,
            next_buffer,
            partial_buffer,
            params: SimulationParams::default(),
            num_particles: 0,
            table_size,
            particle_radius,
            h: particle_radius * smoothing_factor * 2.0,
            prev_inv_dt: 0.0,
        }
    }

    /// Replaces the simulated particles with those of `fluids`.
    pub fn init_from_fluids(&mut self, fluids: &[Fluid]) {
        let mut data = Vec::new();

        for (fluid_id, fluid) in fluids.iter().enumerate() {
            for i in 0..fluid.num_particles() {
                let mut particle: GpuParticle = bytemuck::Zeroable::zeroed();
                for d in 0..crate::math::DIM {
                    particle.position[d] = fluid.positions[i][d];
                    particle.velocity[d] = fluid.velocities[i][d];
                }
                particle.physics = [0.0, 0.0, fluid.particle_mass(i), fluid.density0];
                particle.solve[2] = fluid_id as f32;
                data.push(particle);
            }
        }

        if data.len() > self.particles.capacity() {
            let capacity = data.len();
            self.particles.resize(
                &self.context.device,
                capacity,
                PARTICLE_USAGE,
                "Salva particles",
            );
            self.table_size = (2 * capacity as u32).next_power_of_two();
            self.head_buffer = storage(&self.context, "Salva grid heads", self.table_size as usize);
            self.next_buffer = storage(&self.context, "Salva grid links", capacity);
            self.partial_buffer = storage(
                &self.context,
                "Salva error sums",
                capacity.div_ceil(BLOCK as usize),
            );
        }

        self.num_particles = data.len();
        self.prev_inv_dt = 0.0;
        self.particles.update_range(0, &data);
    }

    /// Moves one particle. Only the changed particles are uploaded before the next step.
    pub fn set_particle(&mut self, index: usize, position: &[f32; 4], velocity: &[f32; 4]) {
        if index < self.num_particles {
            let mut particle = self.particles.cpu_data()[index];
            particle.position = *position;
            particle.velocity = *velocity;
            self.particles.update(index, particle);
        }
    }

    fn shader_params(&self, dt: Real, gravity: &Vector<Real>) -> ShaderParams {
        let mut g = [0.0; 4];
        for d in 0..crate::math::DIM {
            g[d] = gravity[d];
        }
        let h = self.h;
        #[cfg(feature = "dim2")]
        let kernel_norm = (40.0 / 7.0) / (std::f32::consts::PI * h * h);
        #[cfg(feature = "dim3")]
        let kernel_norm = 8.0 / (std::f32::consts::PI * h * h * h);

        ShaderParams {
            gravity: g,
            dt,
            inv_dt: if dt == 0.0 { 0.0 } else { 1.0 / dt },
            prev_inv_dt: self.prev_inv_dt,
            h,
            num_particles: self.num_particles as u32,
            table_size: self.table_size,
            dim: crate::math::DIM as u32,
            min_neighbors: if crate::math::DIM == 2 { 6 } else { 20 },
            kernel_norm,
            viscosity: self.params.viscosity,
            speed_of_sound: self.params.speed_of_sound,
            viscosity_alpha: self.params.viscosity_alpha,
            viscosity_beta: self.params.viscosity_beta,
            max_density_error: self.params.max_density_error,
            max_divergence_error: self.params.max_divergence_error,
            _padding: 0,
        }
    }

    /// Performs one simulation step of length `dt`.
    pub fn step(&mut self, dt: Real, gravity: &Vector<Real>) {
        if self.num_particles == 0 {
            return;
        }

        let params = self.shader_params(dt, gravity);
        self.context
            .queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
        self.particles.sync_to_gpu(&self.context.queue);
        self.prev_inv_dt = params.inv_dt;

        let entries = [
            &self.params_buffer,
            self.particles.buffer(),
            &self.head_buffer,
            &self.next_buffer,
            &self.partial_buffer,
            &self.state_buffer,
        ];
        let entries: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Salva DFSPH bind group"),
                layout: &self.pipelines.layout,
                entries: &entries,
            });

        let n = self.num_particles as u32;
        let per_particle = n.div_ceil(64);
        let blocks = n.div_ceil(BLOCK);
        let p = &self.pipelines;

        let mut encoder = self
            .context
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Salva DFSPH step"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Salva DFSPH"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            let mut run = |pipeline: &ComputePipeline, groups: u32| {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups, 1, 1);
            };

            run(&p.clear_grid, self.table_size.div_ceil(64));
            run(&p.build_grid, per_particle);
            run(&p.compute_densities, per_particle);
            run(&p.compute_alphas, per_particle);

            run(&p.reset_state, 1);
            for _ in 0..self.params.max_divergence_iter {
                run(&p.compute_divergences, per_particle);
                run(&p.sum_errors, blocks);
                run(&p.decide_divergence, 1);
                run(&p.correct_divergence, per_particle);
            }

            run(&p.apply_velocity_changes, per_particle);
            run(&p.compute_accelerations, per_particle);
            run(&p.integrate_accelerations, per_particle);

            run(&p.reset_state, 1);
            for _ in 0..self.params.max_pressure_iter {
                run(&p.predict_densities, per_particle);
                run(&p.sum_errors, blocks);
                run(&p.decide_density, 1);
                run(&p.correct_density, per_particle);
            }

            run(&p.update_positions, per_particle);
        }
        let _ = self.context.queue.submit(Some(encoder.finish()));
    }

    /// Reads the particles back from the GPU. This stalls until the GPU is done.
    pub async fn read_particles(&self) -> Result<Vec<GpuParticle>, String> {
        if self.num_particles == 0 {
            return Ok(Vec::new());
        }

        let size = (self.num_particles * size_of::<GpuParticle>()) as u64;
        let staging = self.context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Salva readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Salva readback"),
            });
        encoder.copy_buffer_to_buffer(self.particles.buffer(), 0, &staging, 0, size);
        let _ = self.context.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = futures::channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = self.context.device.poll(wgpu::Maintain::Wait);
        rx.await
            .map_err(|_| "The map callback was dropped".to_string())?
            .map_err(|e| format!("Failed to map buffer: {:?}", e))?;

        let particles = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        staging.unmap();
        Ok(particles)
    }

    /// Returns the number of particles in the simulation.
    pub fn num_particles(&self) -> usize {
        self.num_particles
    }

    /// The radius of the particles.
    pub fn particle_radius(&self) -> Real {
        self.particle_radius
    }

    /// Returns a reference to the GPU context.
    pub fn context(&self) -> &GpuContext {
        &self.context
    }
}
