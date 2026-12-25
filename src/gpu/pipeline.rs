//! GPU compute pipeline management

use wgpu::{
    BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BufferBindingType, ComputePipeline, ComputePipelineDescriptor, Device,
    PipelineLayoutDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

/// The compute pipelines of the simulation, all sharing one bind group layout.
pub struct GpuPipelines {
    pub(crate) layout: BindGroupLayout,
    pub(crate) clear_grid: ComputePipeline,
    pub(crate) build_grid: ComputePipeline,
    pub(crate) compute_densities: ComputePipeline,
    pub(crate) compute_alphas: ComputePipeline,
    pub(crate) reset_state: ComputePipeline,
    pub(crate) compute_divergences: ComputePipeline,
    pub(crate) predict_densities: ComputePipeline,
    pub(crate) sum_errors: ComputePipeline,
    pub(crate) decide_divergence: ComputePipeline,
    pub(crate) decide_density: ComputePipeline,
    pub(crate) correct_divergence: ComputePipeline,
    pub(crate) correct_density: ComputePipeline,
    pub(crate) apply_velocity_changes: ComputePipeline,
    pub(crate) compute_accelerations: ComputePipeline,
    pub(crate) integrate_accelerations: ComputePipeline,
    pub(crate) update_positions: ComputePipeline,
}

impl GpuPipelines {
    /// Creates all compute pipelines.
    pub fn new(device: &Device) -> Self {
        let entry = |binding: u32, ty: BufferBindingType| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Salva DFSPH bindings"),
            entries: &[
                entry(0, BufferBindingType::Uniform),
                entry(1, storage),
                entry(2, storage),
                entry(3, storage),
                entry(4, storage),
                entry(5, storage),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Salva DFSPH layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Salva DFSPH"),
            source: ShaderSource::Wgsl(include_str!("shaders/dfsph.wgsl").into()),
        });
        let pipeline = |name: &str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            clear_grid: pipeline("clear_grid"),
            build_grid: pipeline("build_grid"),
            compute_densities: pipeline("compute_densities"),
            compute_alphas: pipeline("compute_alphas"),
            reset_state: pipeline("reset_state"),
            compute_divergences: pipeline("compute_divergences"),
            predict_densities: pipeline("predict_densities"),
            sum_errors: pipeline("sum_errors"),
            decide_divergence: pipeline("decide_divergence"),
            decide_density: pipeline("decide_density"),
            correct_divergence: pipeline("correct_divergence"),
            correct_density: pipeline("correct_density"),
            apply_velocity_changes: pipeline("apply_velocity_changes"),
            compute_accelerations: pipeline("compute_accelerations"),
            integrate_accelerations: pipeline("integrate_accelerations"),
            update_positions: pipeline("update_positions"),
            layout,
        }
    }
}
