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
//!
//! Additive integration slice (appended below; the original
//! codegen tests are unchanged): `render_shader_graph_offscreen`
//! pairs the generated fragment with a fixed vertex stage and
//! renders into the shared `Rgba8UnormSrgb` offscreen target, and
//! the appended tests assert measured readback pixels for a
//! constant graph, a view-dependent Fresnel graph, and a sampled
//! texture graph, plus rejection of empty draws and invalid
//! graphs. Pixel expectations account for the sRGB target
//! encoding linear fragment output (see `sprites.rs`'s colour
//! note): linear `0.25` encodes to byte ~137, not 64.

#![forbid(unsafe_code)]

use dabi_asset_types::MeshData;
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    GraphVertex, Mat4, NodeId, OffscreenRenderer, RenderError, SURFACE_PORT_ALBEDO, ShaderEdge,
    ShaderGraph, ShaderGraphDraw, ShaderGraphTexture, ShaderNode, ShaderNodeKind, ShaderType,
    ShaderValue, SpriteTexture, generate_fragment, render_shader_graph_offscreen,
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

/// Warm constant graph for the render integration test: linear
/// albedo `(1.0, 0.25, 0.0)` into `Surface.albedo`. In the shared
/// `Rgba8UnormSrgb` offscreen target that encodes to byte
/// `(255, ~137, 0)` (see the module colour note), not `(255, 64, 0)`.
fn warm_constant_graph() -> ShaderGraph {
    let mut graph = ShaderGraph::default();
    let constant = graph.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([1.0, 0.25, 0.0]),
    });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(constant, surface, SURFACE_PORT_ALBEDO));
    graph
}

/// Texture-sample graph for the render integration test:
/// `TextureSample(0)` at the `Uv` source straight into
/// `Surface.albedo` (the vec4 sample's `.rgb`). Node ids: 0 Uv,
/// 1 `TextureSample`, 2 Surface.
fn texture_sample_graph() -> ShaderGraph {
    let mut graph = ShaderGraph::with_texture_count(1);
    let uv = graph.add_node(ShaderNodeKind::Uv);
    let sampled = graph.add_node(ShaderNodeKind::TextureSample { texture_index: 0 });
    let surface = graph.add_node(ShaderNodeKind::Surface);
    graph.add_edge(edge(uv, sampled, 0));
    graph.add_edge(edge(sampled, surface, SURFACE_PORT_ALBEDO));
    graph
}

fn graph_vertex(position: [f32; 3], uv: [f32; 2]) -> GraphVertex {
    GraphVertex {
        position,
        normal: [0.0, 0.0, 1.0],
        uv,
    }
}

/// One triangle covering the whole clip-space viewport
/// (`(-1,-1)`, `(3,-1)`, `(-1,3)` at identity `view_proj`), with
/// `uv.x`/`.y` following NDC so sampled UVs are a sane gradient.
fn fullscreen_triangle_vertices() -> [GraphVertex; 3] {
    [
        graph_vertex([-1.0, -1.0, 0.0], [0.0, 0.0]),
        graph_vertex([3.0, -1.0, 0.0], [2.0, 0.0]),
        graph_vertex([-1.0, 3.0, 0.0], [0.0, 2.0]),
    ]
}

/// Two triangles forming the unit quad `[-1, 1]^2` in clip space,
/// `uv.x` running `0..=1` left→right and `uv.y` fixed at the
/// texture-row centre `0.5` (for the single-row texture test).
fn quad_vertices() -> [GraphVertex; 6] {
    [
        graph_vertex([-1.0, -1.0, 0.0], [0.0, 0.5]),
        graph_vertex([1.0, -1.0, 0.0], [1.0, 0.5]),
        graph_vertex([1.0, 1.0, 0.0], [1.0, 0.5]),
        graph_vertex([-1.0, -1.0, 0.0], [0.0, 0.5]),
        graph_vertex([1.0, 1.0, 0.0], [1.0, 0.5]),
        graph_vertex([-1.0, 1.0, 0.0], [0.0, 0.5]),
    ]
}

/// Identity-`view_proj` draw parameters for a 64×64 target (the
/// geometry above is authored directly in clip space).
fn graph_draw<'a>(
    vertices: &'a [GraphVertex],
    textures: &'a [ShaderGraphTexture<'a>],
    camera_pos: [f32; 3],
    time: f32,
) -> ShaderGraphDraw<'a> {
    ShaderGraphDraw {
        vertices,
        view_proj: Mat4::IDENTITY,
        camera_pos,
        time,
        textures,
        width: 64,
        height: 64,
    }
}

fn assert_graph_pixel_near(actual: [u8; 4], expected: [u8; 4], tol: i32, what: &str) {
    for i in 0..4 {
        let diff = (i32::from(actual[i]) - i32::from(expected[i])).abs();
        assert!(
            diff <= tol,
            "{what}: channel {i} actual {} expected {} (tol {tol}), pixel {actual:?}",
            actual[i],
            expected[i]
        );
    }
}

#[test]
fn constant_graph_renders_warm_colour_fullscreen() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let graph = warm_constant_graph();
    let vertices = fullscreen_triangle_vertices();
    let draw = graph_draw(&vertices, &[], [0.0, 0.0, 5.0], 0.0);
    let image = render_shader_graph_offscreen(gpu.device(), gpu.queue(), &graph, &draw)
        .expect("constant shader graph render");
    assert_eq!(image.rgba.len(), 64 * 64 * 4);

    // Linear (1.0, 0.25, 0.0) into Rgba8UnormSrgb: red 255, green
    // is the sRGB encoding of 0.25 (~137, not 64), blue 0.
    let expected = [255, 137, 0, 255];
    let centre = image.pixel(32, 32).expect("centre pixel");
    eprintln!("shader-graph constant centre pixel: {centre:?}");
    assert_graph_pixel_near(centre, expected, 2, "constant graph centre");
    // The triangle covers the viewport: every pixel is the colour.
    let matching = image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| (0..4).all(|i| (i32::from(pixel[i]) - i32::from(expected[i])).abs() <= 2))
        .count();
    eprintln!("shader-graph constant matching pixels: {matching}/4096");
    assert_eq!(
        matching,
        64 * 64,
        "fullscreen triangle must cover every pixel"
    );
}

#[test]
fn fresnel_graph_render_is_view_dependent() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    // Clear bytes from an empty mesh render (sibling pattern), for
    // the non-clear coverage count below.
    let clear_renderer = OffscreenRenderer::new(&gpu);
    let clear_image = clear_renderer
        .render_mesh(
            &MeshData::default(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            64,
            64,
        )
        .expect("empty-mesh clear render");
    let clear = clear_image.pixel(0, 0).expect("clear pixel");

    // Camera close on +Z: at the quad centre view_dir ≈ +Z
    // (fresnel ≈ 0, so the reddish albedo shows); toward a corner
    // the interpolated view_dir tilts away from the +Z normal
    // (fresnel grows, mixing toward white). Time 1.0 sets the
    // fresnel power to 1 via the existing fresnel_graph fixture.
    let graph = fresnel_graph();
    let vertices = quad_vertices();
    let draw = graph_draw(&vertices, &[], [0.0, 0.0, 1.0], 1.0);
    let image = render_shader_graph_offscreen(gpu.device(), gpu.queue(), &graph, &draw)
        .expect("fresnel shader graph render");

    let centre = image.pixel(32, 32).expect("centre pixel");
    let corner = image.pixel(4, 4).expect("corner pixel");
    eprintln!(
        "shader-graph fresnel centre pixel: {centre:?}; corner (4,4) pixel: {corner:?}; clear: {clear:?}"
    );
    assert_ne!(centre, corner, "fresnel render must be view-dependent");
    assert!(
        i32::from(corner[1]) > i32::from(centre[1]) + 20,
        "corner (fresnel → white) green channel must exceed centre by >20: centre {centre:?}, corner {corner:?}"
    );
    assert_ne!(centre, clear, "centre must be drawn, not clear");
    assert_ne!(corner, clear, "corner must be drawn, not clear");
    let covered = image.non_clear_pixel_count(clear);
    eprintln!("shader-graph fresnel non-clear pixels: {covered}/4096");
    assert_eq!(covered, 64 * 64, "quad must cover the whole target");
}

#[test]
fn texture_graph_samples_red_left_green_right() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    // 2×1 texture: left texel red, right texel green (row 0 = v 0).
    // sRGB bytes decode to linear on sample and re-encode on
    // write into the sRGB target, so pure texels round-trip.
    let texture = SpriteTexture::from_rgba8(
        gpu.device(),
        gpu.queue(),
        2,
        1,
        &[255, 0, 0, 255, 0, 255, 0, 255],
    )
    .expect("2x1 red/green texture");
    let textures = [ShaderGraphTexture {
        view: texture.view(),
        sampler: texture.sampler(),
    }];

    let graph = texture_sample_graph();
    let vertices = quad_vertices();
    let draw = graph_draw(&vertices, &textures, [0.0, 0.0, 5.0], 0.0);
    let image = render_shader_graph_offscreen(gpu.device(), gpu.queue(), &graph, &draw)
        .expect("texture shader graph render");

    let left = image.pixel(12, 32).expect("left pixel");
    let right = image.pixel(52, 32).expect("right pixel");
    eprintln!("shader-graph texture left pixel: {left:?}; right pixel: {right:?}");
    assert!(
        left[0] > left[1] && left[0] > 150,
        "left sample must be reddish, got {left:?}"
    );
    assert!(
        right[1] > right[0] && right[1] > 150,
        "right sample must be greenish, got {right:?}"
    );
    assert_ne!(left, right, "the two texels must render distinctly");
}

#[test]
fn empty_vertex_list_is_rejected_without_panic() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let graph = warm_constant_graph();
    let draw = graph_draw(&[], &[], [0.0, 0.0, 5.0], 0.0);
    let result = render_shader_graph_offscreen(gpu.device(), gpu.queue(), &graph, &draw);
    assert!(
        matches!(result, Err(RenderError::InvalidMesh(_))),
        "empty vertices must be InvalidMesh, got {result:?}"
    );
}

#[test]
fn invalid_graph_and_missing_texture_are_rejected_without_panic() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let vertices = fullscreen_triangle_vertices();

    // No Surface node: validation fails inside generate_fragment,
    // before any submit.
    let mut invalid = ShaderGraph::default();
    invalid.add_node(ShaderNodeKind::Constant {
        value: ShaderValue::F32x3([1.0, 0.25, 0.0]),
    });
    let draw = graph_draw(&vertices, &[], [0.0, 0.0, 5.0], 0.0);
    let result = render_shader_graph_offscreen(gpu.device(), gpu.queue(), &invalid, &draw);
    assert!(
        matches!(result, Err(RenderError::InvalidShaderGraph(_))),
        "invalid graph must be InvalidShaderGraph, got {result:?}"
    );

    // Valid texture graph, but no texture supplied for index 0.
    let graph = texture_sample_graph();
    let result = render_shader_graph_offscreen(gpu.device(), gpu.queue(), &graph, &draw);
    assert!(
        matches!(result, Err(RenderError::InvalidShaderGraph(_))),
        "missing texture must be InvalidShaderGraph, got {result:?}"
    );
}
