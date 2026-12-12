//! Integration tests for the shader graph (v1 data model + `WGSL`
//! codegen): `ShaderGraph` validation, deterministic
//! [`generate_fragment`] output (exact golden for the minimal
//! graph), and a GPU compile check of generated shaders.
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, the GPU test prints a skip
//! message and returns (mirroring `sprites.rs` / `pbr.rs`); any
//! other device-request error is a real failure. All validation
//! and codegen tests are pure CPU.
//!
//! Scope honesty: codegen + compile-checking only. The generated
//! shader is not wired into the existing hand-written pipelines
//! (feeding its `GraphIn` inputs/bindings is a follow-up slice),
//! so these tests assert the generated *string* and that `wgpu`
//! compiles it — not that anything renders through it yet.

#![forbid(unsafe_code)]

use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    NodeId, RenderError, SURFACE_PORT_ALBEDO, ShaderEdge, ShaderGraph, ShaderNode, ShaderNodeKind,
    ShaderType, ShaderValue, generate_fragment,
};

/// Edge helper for the common single-output-port case.
fn edge(from: NodeId, to: NodeId, to_port: u8) -> ShaderEdge {
    ShaderEdge {
        from: (from, 0),
        to: (to, to_port),
    }
}

/// Minimal valid graph: a constant `vec3` into `Surface.albedo`.
/// Node ids are builder-assigned in add order: `0` = constant,
/// `1` = surface.
fn minimal_graph() -> ShaderGraph {
    let mut graph = ShaderGraph::default();
    let constant = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.25, 0.5, 0.75]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(constant, surface, SURFACE_PORT_ALBEDO));
    graph
}

/// Fresnel graph: `mix(albedo, white, fresnel(N, V, clamp(time, 0, 5)))`
/// into `Surface.albedo`. Node ids in add order: 0 Normal,
/// 1 `ViewDir`, 2 Time, 3 const `0.0`, 4 const `5.0`, 5 Clamp,
/// 6 Fresnel, 7 const albedo, 8 const white, 9 Mix, 10 Surface.
fn fresnel_graph() -> ShaderGraph {
    let mut graph = ShaderGraph::default();
    let normal = graph.add_node(ShaderNodeKind::Normal);
    let view_dir = graph.add_node(ShaderNodeKind::ViewDir);
    let time = graph.add_node(ShaderNodeKind::Time);
    let min = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32(0.0),
    });
    let max = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32(5.0),
    });
    let power = graph.add_node(ShaderNodeKind::Clamp);
    let fresnel = graph.add_node(ShaderNodeKind::Fresnel);
    let albedo = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.8, 0.1, 0.05]),
    });
    let white = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([1.0, 1.0, 1.0]),
    });
    let mixed = graph.add_node(ShaderNodeKind::Mix);
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(time, power, 0));
    graph.add_edge(edge(min, power, 1));
    graph.add_edge(edge(max, power, 2));
    graph.add_edge(edge(normal, fresnel, 0));
    graph.add_edge(edge(view_dir, fresnel, 1));
    graph.add_edge(edge(power, fresnel, 2));
    graph.add_edge(edge(albedo, mixed, 0));
    graph.add_edge(edge(white, mixed, 1));
    graph.add_edge(edge(fresnel, mixed, 2));
    graph.add_edge(edge(mixed, surface, SURFACE_PORT_ALBEDO));
    graph
}

/// Texture graph: `TextureSample(0)` at the `Uv` source, multiplied
/// by a constant `vec4` tint, into `Surface.albedo` (vec4 accepted,
/// `.rgb` taken). Node ids: 0 Uv, 1 `TextureSample`, 2 tint, 3
/// Multiply, 4 Surface.
fn texture_graph() -> ShaderGraph {
    let mut graph = ShaderGraph::with_texture_count(1);
    let uv = graph.add_node(ShaderNodeKind::Uv);
    let sampled = graph.add_node(ShaderNodeKind::TextureSample { texture_index: 0 });
    let tint = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x4([1.0, 0.5, 0.25, 1.0]),
    });
    let multiplied = graph.add_node(ShaderNodeKind::Multiply);
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(uv, sampled, 0));
    graph.add_edge(edge(sampled, multiplied, 0));
    graph.add_edge(edge(tint, multiplied, 1));
    graph.add_edge(edge(multiplied, surface, SURFACE_PORT_ALBEDO));
    graph
}

fn assert_invalid(graph: &ShaderGraph) -> String {
    match graph.validate() {
        Err(RenderError::InvalidShaderGraph(message)) => message,
        Err(other) => panic!("expected InvalidShaderGraph, got {other:?}"),
        Ok(()) => panic!("expected validation to fail, but the graph validated"),
    }
}

#[test]
fn value_types_map_to_wgsl_names_and_literals() {
    assert_eq!(ShaderType::F32.wgsl_name(), "f32");
    assert_eq!(ShaderType::F32x2.wgsl_name(), "vec2<f32>");
    assert_eq!(ShaderType::F32x3.wgsl_name(), "vec3<f32>");
    assert_eq!(ShaderType::F32x4.wgsl_name(), "vec4<f32>");
    assert_eq!(ShaderType::Bool.wgsl_name(), "bool");
    assert_eq!(ShaderValue::F32(0.5).ty(), ShaderType::F32);
    assert_eq!(ShaderValue::F32x3([0.0, 0.0, 0.0]).ty(), ShaderType::F32x3);
    // Rust Display spellings, with `.0` appended to bare integers so
    // the literal stays float-typed in WGSL.
    assert_eq!(ShaderValue::F32(0.5).wgsl_literal(), "0.5");
    assert_eq!(ShaderValue::F32(1.0).wgsl_literal(), "1.0");
    assert_eq!(
        ShaderValue::F32x3([1.0, 0.25, -0.5]).wgsl_literal(),
        "vec3<f32>(1.0, 0.25, -0.5)"
    );
    assert_eq!(ShaderValue::Bool(true).wgsl_literal(), "true");
}

#[test]
fn minimal_graph_generates_exact_golden_wgsl() {
    let graph = minimal_graph();
    assert!(graph.validate().is_ok());
    let expected = r"// Generated by dabi_render shader graph v1.
struct GraphIn {
    @location(0) normal: vec3<f32>,
    @location(1) view_dir: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@fragment
fn main(input: GraphIn) -> @location(0) vec4<f32> {
    let n0: vec3<f32> = vec3<f32>(0.25, 0.5, 0.75);
    let albedo: vec3<f32> = n0;
    let emissive: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);
    let _roughness: f32 = 0.5;
    let _metallic: f32 = 0.0;
    let _normal: vec3<f32> = input.normal;
    return vec4<f32>(albedo + emissive, 1.0);
}
";
    assert_eq!(
        generate_fragment(&graph).expect("minimal graph codegen"),
        expected
    );
}

#[test]
fn codegen_is_deterministic() {
    let graph = fresnel_graph();
    let first = generate_fragment(&graph).expect("fresnel codegen");
    let second = generate_fragment(&graph).expect("fresnel codegen again");
    assert_eq!(first, second, "same graph must generate identical WGSL");
    // A structurally identical rebuilt graph generates the same string.
    assert_eq!(
        first,
        generate_fragment(&fresnel_graph()).expect("rebuilt graph")
    );
    // Node storage order does not matter: ids + topo order decide
    // emission, not the `nodes` Vec order.
    let mut shuffled = minimal_graph();
    shuffled.nodes.reverse();
    assert_eq!(
        generate_fragment(&minimal_graph()).expect("minimal"),
        generate_fragment(&shuffled).expect("shuffled minimal")
    );
}

#[test]
fn fresnel_graph_contains_pow_dot_and_time_uniform() {
    let wgsl = generate_fragment(&fresnel_graph()).expect("fresnel graph codegen");
    assert!(
        wgsl.contains("pow(clamp(1.0 - dot(normalize(n0), normalize(n1)), 0.0, 1.0), n5)"),
        "fresnel expression missing from:\n{wgsl}"
    );
    assert!(
        wgsl.contains("mix(n7, n8, n6)"),
        "mix expression missing:\n{wgsl}"
    );
    // Integral floats are pinned with a `.0` suffix (Display `1` -> `1.0`).
    assert!(
        wgsl.contains("let n8: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);"),
        "{wgsl}"
    );
    assert!(wgsl.contains("let n4: f32 = 5.0;"), "{wgsl}");
    // Time node (texture_count 0) reserves binding 0 for the uniform.
    assert!(wgsl.contains("struct GraphUniforms"), "{wgsl}");
    assert!(
        wgsl.contains("@group(0) @binding(0) var<uniform> graph_uniforms: GraphUniforms;"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("let n2: f32 = graph_uniforms.time;"),
        "{wgsl}"
    );
}

#[test]
fn texture_graph_declares_group_bindings() {
    let wgsl = generate_fragment(&texture_graph()).expect("texture graph codegen");
    assert!(
        wgsl.contains("@group(0) @binding(0) var tex0: texture_2d<f32>;"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("@group(0) @binding(1) var samp0: sampler;"),
        "{wgsl}"
    );
    assert!(wgsl.contains("textureSample(tex0, samp0, n0)"), "{wgsl}");
    // vec4 Multiply output feeds the vec3 albedo port via `.rgb`.
    assert!(wgsl.contains("let albedo: vec3<f32> = n3.rgb;"), "{wgsl}");
}

#[test]
fn multiple_texture_bindings_are_sorted_by_binding() {
    // Texture 1 is authored before texture 0; declarations must
    // still come out sorted by binding index.
    let mut graph = ShaderGraph::with_texture_count(2);
    let uv = graph.add_node(ShaderNodeKind::Uv);
    let tex1 = graph.add_node(ShaderNodeKind::TextureSample { texture_index: 1 });
    let tex0 = graph.add_node(ShaderNodeKind::TextureSample { texture_index: 0 });
    let added = graph.add_node(ShaderNodeKind::Add);
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(uv, tex1, 0));
    graph.add_edge(edge(uv, tex0, 0));
    graph.add_edge(edge(tex1, added, 0));
    graph.add_edge(edge(tex0, added, 1));
    graph.add_edge(edge(added, surface, SURFACE_PORT_ALBEDO));
    let wgsl = generate_fragment(&graph).expect("two-texture codegen");
    let pos = |needle: &str| {
        wgsl.find(needle)
            .unwrap_or_else(|| panic!("{needle:?} missing from:\n{wgsl}"))
    };
    assert!(pos("@binding(0) var tex0") < pos("@binding(1) var samp0"));
    assert!(pos("@binding(1) var samp0") < pos("@binding(2) var tex1"));
    assert!(pos("@binding(2) var tex1") < pos("@binding(3) var samp1"));
}

#[test]
fn cycle_is_rejected() {
    let mut graph = ShaderGraph::default();
    let a = graph.add_node(ShaderNodeKind::Add);
    let b = graph.add_node(ShaderNodeKind::Add);
    let constant = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(a, b, 0));
    graph.add_edge(edge(b, a, 0));
    graph.add_edge(edge(constant, a, 1));
    graph.add_edge(edge(constant, b, 1));
    graph.add_edge(edge(a, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(message.contains("cycle"), "message: {message}");
    assert!(matches!(
        generate_fragment(&graph),
        Err(RenderError::InvalidShaderGraph(_))
    ));
}

#[test]
fn type_mismatch_vec3_into_f32_is_rejected() {
    // Fresnel power (f32 port) fed by a vec3 constant.
    let mut graph = ShaderGraph::default();
    let normal = graph.add_node(ShaderNodeKind::Normal);
    let view_dir = graph.add_node(ShaderNodeKind::ViewDir);
    let bad_power = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([1.0, 2.0, 3.0]),
    });
    let fresnel = graph.add_node(ShaderNodeKind::Fresnel);
    let albedo = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.25, 0.75]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(normal, fresnel, 0));
    graph.add_edge(edge(view_dir, fresnel, 1));
    graph.add_edge(edge(bad_power, fresnel, 2));
    graph.add_edge(edge(albedo, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(message.contains("power"), "message: {message}");

    // Add operands must share one numeric type (vec3 + f32); bool
    // operands are rejected outright.
    let mut mixed = ShaderGraph::default();
    let vec3 = mixed.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let scalar = mixed.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32(0.5),
    });
    let add = mixed.add_node(ShaderNodeKind::Add);
    let surface = mixed.add_node(ShaderNodeKind::Surface);
    mixed.add_edge(edge(vec3, add, 0));
    mixed.add_edge(edge(scalar, add, 1));
    mixed.add_edge(edge(add, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&mixed);
    assert!(message.contains("second input"), "message: {message}");

    let mut boolean = ShaderGraph::default();
    let truth = boolean.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::Bool(true),
    });
    let truth2 = boolean.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::Bool(false),
    });
    let add = boolean.add_node(ShaderNodeKind::Add);
    let surface = boolean.add_node(ShaderNodeKind::Surface);
    boolean.add_edge(edge(truth, add, 0));
    boolean.add_edge(edge(truth2, add, 1));
    let albedo = boolean.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    boolean.add_edge(edge(albedo, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&boolean);
    assert!(message.contains("numeric"), "message: {message}");
}

#[test]
fn missing_surface_is_rejected() {
    let mut graph = ShaderGraph::default();
    graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let message = assert_invalid(&graph);
    assert!(
        message.contains("exactly one Surface"),
        "message: {message}"
    );
}

#[test]
fn multiple_surfaces_are_rejected() {
    let mut graph = minimal_graph();
    let extra_surface = graph.add_node(ShaderNodeKind::Surface);
    // Wire the extra surface too, so the count is the only defect.
    let constant = graph.nodes[0].id;
    graph.add_edge(edge(constant, extra_surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(
        message.contains("exactly one Surface"),
        "message: {message}"
    );
}

#[test]
fn duplicate_input_edge_is_rejected() {
    let mut graph = ShaderGraph::default();
    let a = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let b = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.25, 0.25, 0.25]),
    });
    let add = graph.add_node(ShaderNodeKind::Add);
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(a, add, 0));
    graph.add_edge(edge(b, add, 0));
    graph.add_edge(edge(a, add, 1));
    graph.add_edge(edge(add, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(message.contains("multiple edges"), "message: {message}");
}

#[test]
fn unknown_port_is_rejected() {
    // Unknown input port on the Surface root.
    let mut graph = minimal_graph();
    let constant = graph.nodes[0].id;
    let surface = graph.nodes[1].id;
    graph.edges[0] = edge(constant, surface, 9);
    let message = assert_invalid(&graph);
    assert!(message.contains("unknown input port"), "message: {message}");

    // Unknown output port (v1 outputs are port 0 only).
    let mut graph = minimal_graph();
    let constant = graph.nodes[0].id;
    let surface = graph.nodes[1].id;
    graph.edges[0] = ShaderEdge {
        from: (constant, 1),
        to: (surface, SURFACE_PORT_ALBEDO),
    };
    let message = assert_invalid(&graph);
    assert!(
        message.contains("unknown output port"),
        "message: {message}"
    );

    // Edges out of a Surface node: it has no output port at all.
    let mut graph = minimal_graph();
    let constant = graph.nodes[0].id;
    let surface = graph.nodes[1].id;
    graph.add_edge(edge(surface, constant, 0));
    let message = assert_invalid(&graph);
    assert!(
        message.contains("no output port"),
        "message: {message} (constant has no input ports either)"
    );
}

#[test]
fn unknown_node_is_rejected() {
    let mut graph = minimal_graph();
    let surface = graph.nodes[1].id;
    graph.edges[0] = edge(NodeId(99), surface, SURFACE_PORT_ALBEDO);
    let message = assert_invalid(&graph);
    assert!(message.contains("unknown node"), "message: {message}");

    let mut graph = minimal_graph();
    let constant = graph.nodes[0].id;
    graph.edges[0] = edge(constant, NodeId(42), SURFACE_PORT_ALBEDO);
    let message = assert_invalid(&graph);
    assert!(message.contains("unknown node"), "message: {message}");
}

#[test]
fn texture_binding_out_of_bounds_is_rejected() {
    let mut graph = ShaderGraph::with_texture_count(1);
    let uv = graph.add_node(ShaderNodeKind::Uv);
    let sampled = graph.add_node(ShaderNodeKind::TextureSample { texture_index: 1 });
    let albedo = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(uv, sampled, 0));
    graph.add_edge(edge(albedo, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(
        message.contains("texture_index 1") && message.contains("texture_count 1"),
        "message: {message}"
    );

    // Any texture index is out of bounds when no textures declared.
    let mut graph = ShaderGraph::default();
    let uv = graph.add_node(ShaderNodeKind::Uv);
    let sampled = graph.add_node(ShaderNodeKind::TextureSample { texture_index: 0 });
    let albedo = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(uv, sampled, 0));
    graph.add_edge(edge(albedo, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(message.contains("texture_count 0"), "message: {message}");
}

#[test]
fn missing_required_input_is_rejected() {
    let mut graph = ShaderGraph::default();
    let constant = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
    });
    let add = graph.add_node(ShaderNodeKind::Add);
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(constant, add, 0));
    // Add port 1 deliberately unwired.
    graph.add_edge(edge(add, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(message.contains("required input"), "message: {message}");
}

#[test]
fn duplicate_node_id_is_rejected() {
    // Hand-built graph bypassing the builder id assignment.
    let graph = ShaderGraph {
        nodes: vec![
            ShaderNode {
                id: NodeId(0),
                kind: ShaderNodeKind::Constant {
                    value: ShaderValue::F32x3([0.5, 0.5, 0.5]),
                },
            },
            ShaderNode {
                id: NodeId(0),
                kind: ShaderNodeKind::Constant {
                    value: ShaderValue::F32x3([0.25, 0.25, 0.25]),
                },
            },
            ShaderNode {
                id: NodeId(1),
                kind: ShaderNodeKind::Surface,
            },
        ],
        edges: vec![ShaderEdge {
            from: (NodeId(0), 0),
            to: (NodeId(1), SURFACE_PORT_ALBEDO),
        }],
        texture_count: 0,
    };
    let message = assert_invalid(&graph);
    assert!(message.contains("duplicate"), "message: {message}");
}

#[test]
fn non_finite_constant_is_rejected() {
    let mut graph = ShaderGraph::default();
    let constant = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([f32::INFINITY, 0.5, 0.5]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(constant, surface, SURFACE_PORT_ALBEDO));
    let message = assert_invalid(&graph);
    assert!(message.contains("finite"), "message: {message}");
}

/// `None` means "no adapter on this machine; skip the GPU test"
/// (same gate as the sibling render integration tests).
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU shader-graph test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

#[test]
fn generated_wgsl_compiles_on_gpu() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let graphs = [
        (
            "minimal",
            generate_fragment(&minimal_graph()).expect("minimal codegen"),
        ),
        (
            "fresnel",
            generate_fragment(&fresnel_graph()).expect("fresnel codegen"),
        ),
        (
            "texture",
            generate_fragment(&texture_graph()).expect("texture codegen"),
        ),
    ];
    for (name, wgsl) in &graphs {
        let module = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dabi shader graph test"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let info = pollster::block_on(module.get_compilation_info());
        let errors: Vec<String> = info
            .messages
            .iter()
            .filter(|message| message.message_type == wgpu::CompilationMessageType::Error)
            .map(|message| message.message.clone())
            .collect();
        eprintln!(
            "shader-graph GPU compile {name}: {} message(s), {} error(s)",
            info.messages.len(),
            errors.len()
        );
        assert!(
            errors.is_empty(),
            "{name} generated WGSL failed to compile: {errors:?}\n{wgsl}"
        );
    }
}
