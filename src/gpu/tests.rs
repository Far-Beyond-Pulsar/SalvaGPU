//! Parity with the CPU solver, on a software adapter so that no graphics card is needed.

use super::{GpuContext, GpuFluidSolver, GpuParticle};
use crate::math::{Point, Real, Vector, DIM};
use crate::object::interaction_groups::InteractionGroups;
use crate::object::Fluid;
use crate::solver::{ArtificialViscosity, DFSPHSolver};
use crate::LiquidWorld;
use wgpu::{Backends, PowerPreference};

const RADIUS: Real = 0.025;
const SMOOTHING: Real = 2.0;
const DT: Real = 0.008;

/// A block of particles whose two halves move towards each other.
fn block(side: usize, spacing: Real, speed: Real, origin: Real) -> Fluid {
    let count = side.pow(DIM as u32);
    let mut positions = Vec::new();
    let mut velocities = Vec::new();
    for n in 0..count {
        let mut p = Point::origin();
        let mut index = n;
        for d in 0..DIM {
            p[d] = origin + (index % side) as Real * spacing;
            index /= side;
        }
        let mut v = Vector::zeros();
        v[0] = if n % side < side / 2 { speed } else { -speed };
        positions.push(p);
        velocities.push(v);
    }
    let mut fluid = Fluid::new(positions, RADIUS, 1.0, InteractionGroups::all());
    fluid.velocities = velocities;
    fluid
}

fn gravity() -> Vector<Real> {
    let mut g = Vector::zeros();
    g[1] = -9.81;
    g
}

fn software_context() -> Option<GpuContext> {
    // DX12 has WARP and Vulkan may have llvmpipe; both run on the CPU.
    [Backends::DX12, Backends::VULKAN]
        .into_iter()
        .find_map(|backends| {
            pollster::block_on(GpuContext::with_adapter_options(
                backends,
                PowerPreference::LowPower,
                true,
            ))
            .map_err(|e| eprintln!("{backends:?}: {e}"))
            .ok()
        })
}

/// Largest position and velocity difference between the CPU and the GPU after `steps`.
fn compare(context: GpuContext, make: impl Fn() -> Vec<Fluid>, viscosity: Real, steps: usize) {
    let mut world = LiquidWorld::new(
        DFSPHSolver::<crate::kernel::CubicSplineKernel>::new(),
        RADIUS,
        SMOOTHING,
    );
    let handles: Vec<_> = make()
        .into_iter()
        .map(|mut fluid| {
            if viscosity != 0.0 {
                fluid
                    .nonpressure_forces
                    .push(Box::new(ArtificialViscosity::new(viscosity, 0.0)));
            }
            world.add_fluid(fluid)
        })
        .collect();

    let fluids = make();
    let count: usize = fluids.iter().map(Fluid::num_particles).sum();
    let mut gpu = GpuFluidSolver::with_context(context, 1, RADIUS, SMOOTHING);
    gpu.params.viscosity = viscosity;
    gpu.init_from_fluids(&fluids);

    for _ in 0..steps {
        world.step(DT, &gravity());
        gpu.step(DT, &gravity());
    }

    let particles: Vec<GpuParticle> = pollster::block_on(gpu.read_particles()).unwrap();
    assert_eq!(particles.len(), count);

    let mut position_error: Real = 0.0;
    let mut velocity_error: Real = 0.0;
    let mut moved: Real = 0.0;
    let mut k = 0;
    for (handle, start) in handles.iter().zip(&fluids) {
        let fluid = world.fluids().get(*handle).unwrap();
        for i in 0..fluid.num_particles() {
            let mut dp = Vector::zeros();
            let mut dv = Vector::zeros();
            for d in 0..DIM {
                dp[d] = fluid.positions[i][d] - particles[k].position[d];
                dv[d] = fluid.velocities[i][d] - particles[k].velocity[d];
            }
            position_error = position_error.max(dp.norm());
            velocity_error = velocity_error.max(dv.norm());
            moved = moved.max((fluid.positions[i] - start.positions[i]).norm());
            k += 1;
        }
    }

    println!("moved {moved}, position error {position_error}, velocity error {velocity_error}");
    assert!(moved > RADIUS * 0.1, "the scene must move");
    assert!(position_error < 1.0e-3, "position error {position_error}");
    assert!(velocity_error < 2.0e-2, "velocity error {velocity_error}");
}

macro_rules! software_or_skip {
    () => {
        match software_context() {
            Some(context) => context,
            None => {
                eprintln!("skipped: no software adapter");
                return;
            }
        }
    };
}

fn side() -> usize {
    if DIM == 2 {
        16
    } else {
        7
    }
}

#[test]
fn colliding_halves_match_the_cpu() {
    let context = software_or_skip!();
    compare(context, || vec![block(side(), 0.045, 0.6, 0.5)], 0.0, 10);
}

#[test]
fn viscosity_matches_the_cpu() {
    let context = software_or_skip!();
    compare(context, || vec![block(side(), 0.045, 0.6, -0.4)], 0.05, 10);
}

#[test]
fn a_moved_particle_is_uploaded_alone() {
    let context = software_or_skip!();
    let mut gpu = GpuFluidSolver::with_context(context, 8, RADIUS, SMOOTHING);
    gpu.init_from_fluids(&[block(4, 0.2, 0.0, 0.0)]);
    gpu.step(DT, &Vector::zeros());
    gpu.set_particle(1, &[5.0, 5.0, 0.0, 0.0], &[0.0; 4]);
    gpu.step(DT, &Vector::zeros());
    let particles = pollster::block_on(gpu.read_particles()).unwrap();
    assert!((particles[1].position[0] - 5.0).abs() < 1.0e-4);
    assert!(particles[0].position[0].abs() < 1.0e-4);
}
