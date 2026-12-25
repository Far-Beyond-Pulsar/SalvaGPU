# GPU Acceleration for Salva

`gpu::GpuFluidSolver` runs this crate's DFSPH solver in wgpu compute shaders. Enable it with
the `gpu-acceleration` feature of `salva2d` or `salva3d`.

```rust,ignore
let mut solver = GpuFluidSolver::new(10_000, particle_radius, smoothing_factor).await?;
solver.params.viscosity = 0.01; // `ArtificialViscosity`; 0 (the default) disables it.
solver.init_from_fluids(&fluids);
solver.step(dt, &gravity);
let particles = solver.read_particles().await?; // stalls: for debugging and tests
```

## What a step does

The same passes, in the same order, as `DFSPHSolver::step`: a hashed neighbour grid,
densities, alphas, the divergence solve, gravity and viscosity, the pressure solve and the
position update. Both solves stop on the same error thresholds as the CPU. The test is done
on the GPU, so a step needs no readback. Particle data stays on the GPU between steps;
`set_particle` uploads only the particles that changed.

## Limits

- Fluids only: no boundary particles, no coupling with rigid bodies, no interaction groups.
- Of the non-pressure forces only artificial viscosity, one coefficient for all fluids.
- With several fluids the solve stops on the average error of all particles; the CPU takes
  the worst fluid's average, so iteration counts can differ.
- The iteration passes are recorded up to their maximum; after convergence they return at once.
- Every particle walks its neighbour lists again in every pass. No performance numbers have
  been measured; run the `gpu_benchmark` examples to get them.

## Tests

`cargo test -p salva2d --features gpu-acceleration` (and `salva3d`) compares the solver with
the CPU one on a software adapter (WARP, lavapipe or SwiftShader) and skips when there is
none. `examples2d`'s `parity_test` does the same on the default adapter.
