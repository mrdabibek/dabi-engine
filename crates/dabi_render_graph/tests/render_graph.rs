use dabi_render_graph::{GraphError, PassSpec, RenderGraph, ResourceKind};

#[test]
fn linear_chain_orders_producer_before_consumer() {
    let mut graph = RenderGraph::new(&["input"]);
    graph
        .add_pass(PassSpec::new("a").reads(["input"]).writes(["mid"]))
        .unwrap();
    graph
        .add_pass(PassSpec::new("b").reads(["mid"]).writes(["output"]))
        .unwrap();
    assert_eq!(graph.topological_order().unwrap(), ["a", "b"]);
}

#[test]
fn linear_chain_added_in_reverse_still_orders_correctly() {
    let mut graph = RenderGraph::new(&["input"]);
    graph
        .add_pass(PassSpec::new("b").reads(["mid"]).writes(["output"]))
        .unwrap();
    graph
        .add_pass(PassSpec::new("a").reads(["input"]).writes(["mid"]))
        .unwrap();
    assert_eq!(graph.topological_order().unwrap(), ["a", "b"]);
}

#[test]
fn diamond_has_deterministic_exact_order() {
    let mut graph = RenderGraph::new(&[]);
    graph.add_pass(PassSpec::new("a").writes(["x"])).unwrap();
    graph
        .add_pass(PassSpec::new("b").reads(["x"]).writes(["y"]))
        .unwrap();
    graph
        .add_pass(PassSpec::new("c").reads(["x"]).writes(["z"]))
        .unwrap();
    graph
        .add_pass(PassSpec::new("d").reads(["y", "z"]))
        .unwrap();
    assert_eq!(graph.topological_order().unwrap(), ["a", "b", "c", "d"]);
}

#[test]
fn cycle_error_contains_both_passes_in_insertion_order() {
    let mut graph = RenderGraph::new(&[]);
    graph
        .add_pass(PassSpec::new("a").reads(["from_b"]).writes(["from_a"]))
        .unwrap();
    graph
        .add_pass(PassSpec::new("b").reads(["from_a"]).writes(["from_b"]))
        .unwrap();
    let err = graph.topological_order().unwrap_err();
    assert_eq!(
        err,
        GraphError::Cycle(vec!["a".to_string(), "b".to_string()])
    );
}

#[test]
fn unproduced_read_is_an_error() {
    let mut graph = RenderGraph::new(&[]);
    graph
        .add_pass(PassSpec::new("present").reads(["missing"]))
        .unwrap();
    let err = graph.topological_order().unwrap_err();
    assert_eq!(
        err,
        GraphError::UnproducedResource {
            pass: "present".to_string(),
            resource: "missing".to_string(),
        }
    );
}

#[test]
fn external_input_read_is_allowed_without_producer() {
    let mut graph = RenderGraph::new(&["scene_color"]);
    graph
        .add_pass(
            PassSpec::new("present")
                .reads(["scene_color"])
                .writes(["swapchain"]),
        )
        .unwrap();
    assert_eq!(graph.topological_order().unwrap(), ["present"]);
}

#[test]
fn duplicate_pass_name_is_an_error_and_graph_is_unchanged() {
    let mut graph = RenderGraph::new(&[]);
    graph.add_pass(PassSpec::new("shadow")).unwrap();
    let err = graph.add_pass(PassSpec::new("shadow")).unwrap_err();
    assert_eq!(err, GraphError::DuplicatePass("shadow".to_string()));
    assert_eq!(graph.pass_count(), 1);
    assert_eq!(graph.pass_names(), ["shadow"]);
}

#[test]
fn read_and_write_of_same_resource_is_an_error() {
    let mut graph = RenderGraph::new(&[]);
    let err = graph
        .add_pass(PassSpec::new("blur").reads(["tex"]).writes(["tex"]))
        .unwrap_err();
    assert_eq!(
        err,
        GraphError::ReadWriteSameResource {
            pass: "blur".to_string(),
            resource: "tex".to_string(),
        }
    );
    assert_eq!(graph.pass_count(), 0);
}

#[test]
fn duplicate_read_entry_is_an_error() {
    let mut graph = RenderGraph::new(&[]);
    let err = graph
        .add_pass(PassSpec::new("p").reads(["tex", "tex"]))
        .unwrap_err();
    assert_eq!(
        err,
        GraphError::DuplicateResource {
            pass: "p".to_string(),
            resource: "tex".to_string(),
            kind: ResourceKind::Read,
        }
    );
}

#[test]
fn empty_graph_orders_to_empty_vec() {
    let graph = RenderGraph::new(&[]);
    assert_eq!(graph.topological_order().unwrap(), Vec::<String>::new());
    assert_eq!(graph.pass_count(), 0);
    assert_eq!(graph.pass_names(), Vec::<&str>::new());
    assert!(!graph.contains_pass("anything"));
}

#[test]
fn single_pass_without_resources_is_ok() {
    let mut graph = RenderGraph::new(&[]);
    graph.add_pass(PassSpec::new("clear")).unwrap();
    assert_eq!(graph.topological_order().unwrap(), ["clear"]);
    assert_eq!(graph.pass_count(), 1);
    assert!(graph.contains_pass("clear"));
    assert!(!graph.contains_pass("Clear"));
}

#[test]
fn independent_passes_tie_break_by_insertion_not_alphabet() {
    let mut graph = RenderGraph::new(&[]);
    graph.add_pass(PassSpec::new("zeta")).unwrap();
    graph.add_pass(PassSpec::new("alpha")).unwrap();
    assert_eq!(graph.topological_order().unwrap(), ["zeta", "alpha"]);
    assert_eq!(graph.pass_names(), ["zeta", "alpha"]);
}
