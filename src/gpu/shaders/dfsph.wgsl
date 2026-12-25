// DFSPH for fluid particles, pass for pass the same as `DFSPHSolver::step` on the CPU.
//
// Neighbours come from a hashed grid of cells of size `h`, stored as one linked list per
// table slot (`head` / `next`). Every contact is a pair closer than `h`, itself included.

struct Params {
    gravity: vec4<f32>,
    dt: f32,
    inv_dt: f32,
    // Inverse of the previous step length (0 on the first step), as the CPU uses it.
    prev_inv_dt: f32,
    h: f32,
    num_particles: u32,
    table_size: u32,
    dim: u32,
    min_neighbors: u32,
    kernel_norm: f32,
    viscosity: f32,
    speed_of_sound: f32,
    viscosity_alpha: f32,
    viscosity_beta: f32,
    max_density_error: f32,
    max_divergence_error: f32,
    _padding: u32,
}

struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
    acceleration: vec4<f32>,
    velocity_change: vec4<f32>,
    // density, alpha, mass, rest density
    physics: vec4<f32>,
    // divergence or predicted density, error, fluid index, neighbour count
    solve: vec4<f32>,
}

struct State {
    done: u32,
    iteration: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> head: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> next: array<u32>;
@group(0) @binding(4) var<storage, read_write> partial_sums: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: State;

const BLOCK: u32 = 256u;

fn cell_of(p: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(p / params.h));
}

fn slot_of(c: vec3<i32>) -> u32 {
    let u = bitcast<vec3<u32>>(c);
    return ((u.x * 73856093u) ^ (u.y * 19349663u) ^ (u.z * 83492791u)) % params.table_size;
}

// The cubic spline of `kernel::CubicSplineKernel` (support radius `h`).
fn kernel(r: f32) -> f32 {
    let q = r / params.h;
    var w = 0.0;
    if (q <= 0.5) {
        w = 1.0 + (q * q * q - q * q) * 6.0;
    } else if (q <= 1.0) {
        let t = 1.0 - q;
        w = t * t * t * 2.0;
    }
    return params.kernel_norm * w;
}

fn kernel_gradient(d: vec3<f32>) -> vec3<f32> {
    let r = length(d);
    if (r <= 1.1920929e-7) {
        return vec3<f32>(0.0);
    }
    let q = r / params.h;
    if (q > 1.0 || q <= 1.0e-5) {
        return vec3<f32>(0.0);
    }
    var w: f32;
    if (q <= 0.5) {
        w = (q * 3.0 - 2.0) * q * 6.0;
    } else {
        let t = 1.0 - q;
        w = -t * t * 6.0;
    }
    return (d / r) * (params.kernel_norm * w / params.h);
}

// The `n`-th of the 9 (2D) or 27 (3D) cells around `c`.
fn neighbor_cell(c: vec3<i32>, n: u32) -> vec3<i32> {
    var o = vec3<i32>(i32(n % 3u) - 1, i32((n / 3u) % 3u) - 1, 0);
    if (params.dim == 3u) {
        o.z = i32(n / 9u) - 1;
    }
    return c + o;
}

fn neighbor_cell_count() -> u32 {
    return select(9u, 27u, params.dim == 3u);
}

fn in_range(i: u32) -> bool {
    return i < params.num_particles;
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.table_size) {
        atomicStore(&head[id.x], 0u);
    }
}

@compute @workgroup_size(64)
fn build_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    let slot = slot_of(cell_of(particles[i].position.xyz));
    next[i] = atomicExchange(&head[slot], i + 1u);
}

@compute @workgroup_size(64)
fn compute_densities(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    let pi = particles[i].position.xyz;
    let ci = cell_of(pi);
    var density = 0.0;
    var count = 0u;
    for (var n = 0u; n < neighbor_cell_count(); n++) {
        let c = neighbor_cell(ci, n);
        for (var e = atomicLoad(&head[slot_of(c)]); e != 0u; e = next[e - 1u]) {
            let j = e - 1u;
            let pj = particles[j].position.xyz;
            // Two cells can share a slot: take each particle from its own cell only.
            if (any(cell_of(pj) != c)) { continue; }
            let d = pi - pj;
            if (dot(d, d) > params.h * params.h) { continue; }
            density += particles[j].physics.z * kernel(length(d));
            count += 1u;
        }
    }
    particles[i].physics.x = density;
    particles[i].solve.w = f32(count);
}

@compute @workgroup_size(64)
fn compute_alphas(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    let pi = particles[i].position.xyz;
    let ci = cell_of(pi);
    var grad_sum = vec3<f32>(0.0);
    var squared_sum = 0.0;
    for (var n = 0u; n < neighbor_cell_count(); n++) {
        let c = neighbor_cell(ci, n);
        for (var e = atomicLoad(&head[slot_of(c)]); e != 0u; e = next[e - 1u]) {
            let j = e - 1u;
            let pj = particles[j].position.xyz;
            if (any(cell_of(pj) != c)) { continue; }
            let d = pi - pj;
            if (dot(d, d) > params.h * params.h) { continue; }
            let g = kernel_gradient(d) * particles[j].physics.z;
            squared_sum += dot(g, g);
            grad_sum += g;
        }
    }
    let denominator = squared_sum + dot(grad_sum, grad_sum);
    var alpha = 0.0;
    if (denominator > 1.0e-5) {
        alpha = 1.0 / denominator;
    }
    particles[i].physics.y = alpha;
}

@compute @workgroup_size(1)
fn reset_state() {
    state.done = 0u;
    state.iteration = 0u;
}

// sum over neighbours of m_j (v_i - v_j) . grad W_ij, with the pending velocity changes.
fn velocity_divergence(i: u32) -> f32 {
    let pi = particles[i].position.xyz;
    let vi = particles[i].velocity.xyz + particles[i].velocity_change.xyz;
    let ci = cell_of(pi);
    var sum = 0.0;
    for (var n = 0u; n < neighbor_cell_count(); n++) {
        let c = neighbor_cell(ci, n);
        for (var e = atomicLoad(&head[slot_of(c)]); e != 0u; e = next[e - 1u]) {
            let j = e - 1u;
            let pj = particles[j].position.xyz;
            if (any(cell_of(pj) != c)) { continue; }
            let d = pi - pj;
            if (dot(d, d) > params.h * params.h) { continue; }
            let vj = particles[j].velocity.xyz + particles[j].velocity_change.xyz;
            sum += particles[j].physics.z * dot(vi - vj, kernel_gradient(d));
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn compute_divergences(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i) || state.done != 0u) { return; }
    var divergence = 0.0;
    if (u32(particles[i].solve.w) >= params.min_neighbors) {
        divergence = max(velocity_divergence(i), 0.0);
    }
    particles[i].solve.x = divergence;
    particles[i].solve.y = divergence / particles[i].physics.w;
}

@compute @workgroup_size(64)
fn predict_densities(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i) || state.done != 0u) { return; }
    let predicted = particles[i].physics.x + velocity_divergence(i) * params.dt;
    particles[i].solve.x = predicted;
    particles[i].solve.y = max(predicted / particles[i].physics.w - 1.0, 0.0);
}

// Sums the errors of one block of particles per invocation.
@compute @workgroup_size(1)
fn sum_errors(@builtin(global_invocation_id) id: vec3<u32>) {
    if (state.done != 0u) { return; }
    var sum = 0.0;
    let end = min((id.x + 1u) * BLOCK, params.num_particles);
    for (var i = id.x * BLOCK; i < end; i++) {
        sum += particles[i].solve.y;
    }
    partial_sums[id.x] = sum;
}

// Marks the solve as done when the average error is small enough (after one iteration).
fn decide(max_error: f32) {
    if (state.done != 0u) { return; }
    var sum = 0.0;
    let blocks = (params.num_particles + BLOCK - 1u) / BLOCK;
    for (var k = 0u; k < blocks; k++) {
        sum += partial_sums[k];
    }
    if (state.iteration >= 1u && sum / f32(params.num_particles) <= max_error) {
        state.done = 1u;
    }
    state.iteration += 1u;
}

@compute @workgroup_size(1)
fn decide_divergence() {
    decide(params.max_divergence_error * params.prev_inv_dt * 0.01);
}

@compute @workgroup_size(1)
fn decide_density() {
    decide(params.max_density_error);
}

@compute @workgroup_size(64)
fn correct_divergence(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i) || state.done != 0u) { return; }
    let pi = particles[i].position.xyz;
    let ci = cell_of(pi);
    let ki = particles[i].solve.x * particles[i].physics.y;
    var change = particles[i].velocity_change.xyz;
    for (var n = 0u; n < neighbor_cell_count(); n++) {
        let c = neighbor_cell(ci, n);
        for (var e = atomicLoad(&head[slot_of(c)]); e != 0u; e = next[e - 1u]) {
            let j = e - 1u;
            let pj = particles[j].position.xyz;
            if (any(cell_of(pj) != c)) { continue; }
            let d = pi - pj;
            if (dot(d, d) > params.h * params.h) { continue; }
            let kj = particles[j].solve.x * particles[j].physics.y;
            change += kernel_gradient(d) * (-(ki + kj) * particles[j].physics.z);
        }
    }
    particles[i].velocity_change = vec4<f32>(change, 0.0);
}

@compute @workgroup_size(64)
fn correct_density(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i) || state.done != 0u) { return; }
    let pi = particles[i].position.xyz;
    let ci = cell_of(pi);
    let ki = (particles[i].solve.x - particles[i].physics.w) * particles[i].physics.y;
    var change = particles[i].velocity_change.xyz;
    for (var n = 0u; n < neighbor_cell_count(); n++) {
        let c = neighbor_cell(ci, n);
        for (var e = atomicLoad(&head[slot_of(c)]); e != 0u; e = next[e - 1u]) {
            let j = e - 1u;
            let pj = particles[j].position.xyz;
            if (any(cell_of(pj) != c)) { continue; }
            let d = pi - pj;
            if (dot(d, d) > params.h * params.h) { continue; }
            let kj = (particles[j].solve.x - particles[j].physics.w) * particles[j].physics.y;
            let kij = max(ki, 0.0) + max(kj, 0.0);
            if (kij > 0.0) {
                change -= kernel_gradient(d) * (kij * particles[j].physics.z * params.inv_dt);
            }
        }
    }
    particles[i].velocity_change = vec4<f32>(change, 0.0);
}

@compute @workgroup_size(64)
fn apply_velocity_changes(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    particles[i].velocity += particles[i].velocity_change;
    particles[i].velocity_change = vec4<f32>(0.0);
}

// Gravity and artificial viscosity (`ArtificialViscosity` between particles of one fluid).
@compute @workgroup_size(64)
fn compute_accelerations(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    var acceleration = params.gravity.xyz;
    if (params.viscosity != 0.0) {
        let pi = particles[i].position.xyz;
        let vi = particles[i].velocity.xyz;
        let ci = cell_of(pi);
        for (var n = 0u; n < neighbor_cell_count(); n++) {
            let c = neighbor_cell(ci, n);
            for (var e = atomicLoad(&head[slot_of(c)]); e != 0u; e = next[e - 1u]) {
                let j = e - 1u;
                let pj = particles[j].position.xyz;
                if (any(cell_of(pj) != c)) { continue; }
                let d = pi - pj;
                if (dot(d, d) > params.h * params.h) { continue; }
                if (particles[j].solve.z != particles[i].solve.z) { continue; }
                let vr = dot(d, vi - particles[j].velocity.xyz);
                if (vr >= 0.0) { continue; }
                let density = (particles[i].physics.x + particles[j].physics.x) * 0.5;
                let mu = params.h * vr / (dot(d, d) + params.h * params.h * 0.01);
                let strength = params.viscosity
                    * (params.speed_of_sound * params.viscosity_alpha * mu
                        - params.viscosity_beta * mu * mu);
                acceleration += kernel_gradient(d) * (strength * particles[j].physics.z / density);
            }
        }
    }
    particles[i].acceleration = vec4<f32>(acceleration, 0.0);
}

@compute @workgroup_size(64)
fn integrate_accelerations(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    particles[i].velocity_change += particles[i].acceleration * params.dt;
    particles[i].acceleration = vec4<f32>(0.0);
}

// The velocity change is kept: the next step's divergence solve starts from it.
@compute @workgroup_size(64)
fn update_positions(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (!in_range(i)) { return; }
    let moved = (particles[i].velocity.xyz + particles[i].velocity_change.xyz) * params.dt;
    particles[i].position = vec4<f32>(particles[i].position.xyz + moved, 0.0);
}
