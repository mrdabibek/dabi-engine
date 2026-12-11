//! Dabi Engine render graph (seed): pass/resource declarations, topological
//! ordering and hazard validation on the CPU only.
//!
//! # Honest scope
//!
//! This crate performs **no GPU execution**. There are no `wgpu` calls, no
//! backend barriers, no resource lifetime or transient-allocation inference,
//! no pipeline cache and no frame execution of any kind. Those layers are
//! later work (see spec §7 in `Dabi_Engine_MASTER_PROMPT_V2.md`); this seed
//! only decides *whether* a declared graph is well formed and, if so, in
//! which deterministic order its passes may run.
//!
//! Resource identity is a plain `String` name in this seed (see
//! [`ResourceDecl`]). Typed resource IDs are deliberately deferred to a
//! later ADR: string names keep diagnostics human-readable while the pass
//! model is still settling, and the builder APIs accept plain string
//! conversions so migrating to typed IDs later does not change call sites
//! much. Names are compared exactly — case-sensitive, never trimmed.
//!
//! Multiple passes may write the same resource in this seed. Both writers
//! are ordered before every reader of that resource, but the relative
//! order of the writers themselves and any write/write hazard are **not**
//! modelled yet. A single pass listing one resource in both its reads and
//! its writes is rejected, so feedback-style passes need split resources
//! until a later slice models them explicitly.
//!
//! Validation precedence is deterministic and documented per method:
//! [`RenderGraph::add_pass`] checks empty pass name, then duplicate pass
//! name, then empty resource names, then duplicate entries within reads
//! and within writes, then read/write overlap. On any error the graph is
//! left unchanged. [`RenderGraph::topological_order`] checks for
//! unproduced reads *before* cycle detection.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::{self, Display};

/// An explicit declaration of a named resource.
///
/// [`PassSpec`] stores resource names as plain `String`s in this seed (see
/// the crate documentation for why typed IDs are deferred), so this type is
/// the named record of one resource identity: it converts into and out of
/// `String`, and it can be passed anywhere a resource name is consumed
/// through the `Into<String>` / `AsRef<str>` builder and constructor bounds.
///
/// The name is stored exactly as given: never trimmed, and empty names are
/// only rejected when a pass declaring them is added to a [`RenderGraph`]
/// (or filtered out of external inputs), not here.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResourceDecl {
    name: String,
}

impl ResourceDecl {
    /// Create a declaration from anything convertible into a `String` name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }

    /// The declared resource name, exactly as provided.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Consume the declaration and return the owned name.
    #[must_use]
    pub fn into_name(self) -> String {
        self.name
    }
}

impl AsRef<str> for ResourceDecl {
    fn as_ref(&self) -> &str {
        &self.name
    }
}

impl Display for ResourceDecl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

impl From<&ResourceDecl> for String {
    fn from(decl: &ResourceDecl) -> Self {
        decl.name.clone()
    }
}

impl From<&String> for ResourceDecl {
    fn from(name: &String) -> Self {
        Self { name: name.clone() }
    }
}

impl From<&str> for ResourceDecl {
    fn from(name: &str) -> Self {
        Self {
            name: name.to_owned(),
        }
    }
}

impl From<ResourceDecl> for String {
    fn from(decl: ResourceDecl) -> Self {
        decl.name
    }
}

impl From<String> for ResourceDecl {
    fn from(name: String) -> Self {
        Self { name }
    }
}

/// Whether a resource entry in a [`PassSpec`] is a read or a write.
///
/// Appears in [`GraphError`] so failures say which declaration list caused
/// them.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ResourceKind {
    /// The resource is read by the pass.
    Read,
    /// The resource is written by the pass.
    Write,
}

impl Display for ResourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read => f.write_str("read"),
            Self::Write => f.write_str("write"),
        }
    }
}

/// Declaration of one render pass: a name plus the resources it reads and
/// writes.
///
/// Build with [`PassSpec::new`] and append resources with
/// [`PassSpec::reads`] / [`PassSpec::writes`]. Fields stay private; use
/// [`PassSpec::name`], [`PassSpec::read_resources`] and
/// [`PassSpec::write_resources`] to inspect a spec. (The builder methods
/// are named `reads`/`writes`, so the getters cannot reuse those names.)
///
/// Nothing is validated at construction time: an empty pass name or
/// resource name, duplicated entries and read/write overlap are all
/// reported by [`RenderGraph::add_pass`], which owns the precedence rules.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PassSpec {
    name: String,
    reads: Vec<String>,
    writes: Vec<String>,
}

impl PassSpec {
    /// Create a pass spec with no reads or writes yet.
    ///
    /// The name is stored exactly as given. An empty name is accepted here
    /// and rejected by [`RenderGraph::add_pass`] as
    /// [`GraphError::EmptyPassName`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }

    /// Append resources this pass reads, consuming and returning `self`.
    ///
    /// Accepts any iterator of items convertible into `String`, so arrays
    /// of `&str`, `Vec<String>`, [`ResourceDecl`] values and similar all
    /// work. Entries accumulate in call order across repeated calls;
    /// duplicates are not removed here — [`RenderGraph::add_pass`] rejects
    /// them with [`GraphError::DuplicateResource`].
    #[must_use]
    pub fn reads<I, S>(mut self, resources: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.reads.extend(resources.into_iter().map(Into::into));
        self
    }

    /// Append resources this pass writes, consuming and returning `self`.
    ///
    /// Accepts any iterator of items convertible into `String`. Entries
    /// accumulate in call order across repeated calls; duplicates are not
    /// removed here — [`RenderGraph::add_pass`] rejects them with
    /// [`GraphError::DuplicateResource`].
    #[must_use]
    pub fn writes<I, S>(mut self, resources: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.writes.extend(resources.into_iter().map(Into::into));
        self
    }

    /// The pass name, exactly as provided to [`PassSpec::new`].
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Resources this pass reads, in declaration order.
    #[must_use]
    pub fn read_resources(&self) -> &[String] {
        &self.reads
    }

    /// Resources this pass writes, in declaration order.
    #[must_use]
    pub fn write_resources(&self) -> &[String] {
        &self.writes
    }
}

/// Errors reported while declaring passes or ordering a [`RenderGraph`].
///
/// The `Display` text is written for logs and diagnostics; match on the
/// variants programmatically instead of parsing messages.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum GraphError {
    /// A pass with this name was already added to the graph.
    #[error("duplicate pass name \"{0}\"")]
    DuplicatePass(String),
    /// A pass name must not be empty.
    #[error("pass name must not be empty")]
    EmptyPassName,
    /// One pass listed the same resource as both a read and a write.
    /// Feedback hazards are rejected in this seed; split the resource.
    #[error("pass \"{pass}\" lists resource \"{resource}\" as both read and write")]
    ReadWriteSameResource {
        /// Name of the offending pass.
        pass: String,
        /// The resource listed as both read and write.
        resource: String,
    },
    /// One pass listed the same resource more than once within its reads
    /// or within its writes.
    #[error(
        "pass \"{pass}\" lists resource \"{resource}\" more than once in its {kind} declarations"
    )]
    DuplicateResource {
        /// Name of the offending pass.
        pass: String,
        /// The duplicated resource name.
        resource: String,
        /// Which declaration list (`read` or `write`) contained it.
        kind: ResourceKind,
    },
    /// One pass declared an empty resource name in its reads or writes.
    #[error("pass \"{pass}\" declares an empty resource name in its {kind} declarations")]
    EmptyResourceName {
        /// Name of the offending pass.
        pass: String,
        /// Which declaration list (`read` or `write`) contained it.
        kind: ResourceKind,
    },
    /// A pass reads a resource that no pass writes and that was not
    /// declared as an external input.
    #[error(
        "pass \"{pass}\" reads resource \"{resource}\" that no pass writes and that is not an external input"
    )]
    UnproducedResource {
        /// Name of the reading pass.
        pass: String,
        /// The resource with no producer.
        resource: String,
    },
    /// The pass dependencies contain a directed cycle. The names are the
    /// passes that lie *on* a directed cycle, in insertion order; passes
    /// that merely depend on a cycle are excluded.
    #[error("render graph contains a cycle involving passes: {0:?}")]
    Cycle(Vec<String>),
}

/// A set of declared passes plus the external resources they may read.
///
/// Passes are stored in insertion order, which is both the tie-break rule
/// for [`RenderGraph::topological_order`] and the reporting order for
/// [`GraphError::Cycle`].
///
/// # Example
///
/// ```
/// use dabi_render_graph::{PassSpec, RenderGraph};
///
/// let mut graph = RenderGraph::new(&["input"]);
/// graph
///     .add_pass(PassSpec::new("a").reads(["input"]).writes(["mid"]))
///     .unwrap();
/// graph
///     .add_pass(PassSpec::new("b").reads(["mid"]).writes(["output"]))
///     .unwrap();
/// assert_eq!(graph.topological_order().unwrap(), ["a", "b"]);
/// ```
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RenderGraph {
    passes: Vec<PassSpec>,
    externals: Vec<String>,
}

impl RenderGraph {
    /// Create an empty graph whose passes may read the given external
    /// resources without any producer pass.
    ///
    /// External resources model values produced outside the graph, such as
    /// the `swapchain` surface texture or a `scene_color` handed in by the
    /// host. Duplicate entries are deduplicated (first occurrence wins)
    /// and empty names are ignored, since this constructor cannot fail.
    #[must_use]
    pub fn new(external_inputs: &[&str]) -> Self {
        Self {
            passes: Vec::new(),
            externals: collect_externals(external_inputs.iter().copied()),
        }
    }

    /// Create an empty graph from any iterator of external resource names.
    ///
    /// Same deduplication and empty-name filtering as [`RenderGraph::new`].
    /// Items only need `AsRef<str>`, so `String`, `&str` and
    /// [`ResourceDecl`] values all qualify.
    #[must_use]
    pub fn with_external_inputs<I, S>(external_inputs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self {
            passes: Vec::new(),
            externals: collect_externals(external_inputs),
        }
    }

    /// External resource names, deduplicated, in declaration order.
    #[must_use]
    pub fn external_inputs(&self) -> &[String] {
        &self.externals
    }

    /// Add a pass to the graph.
    ///
    /// Validation precedence, first failure wins:
    ///
    /// 1. empty pass name → [`GraphError::EmptyPassName`]
    /// 2. duplicate pass name → [`GraphError::DuplicatePass`]
    /// 3. empty resource name (reads first, then writes) →
    ///    [`GraphError::EmptyResourceName`]
    /// 4. duplicate entry within reads, then within writes →
    ///    [`GraphError::DuplicateResource`]
    /// 5. same resource in reads and writes (first overlap in read
    ///    declaration order) → [`GraphError::ReadWriteSameResource`]
    ///
    /// On any error the graph is left unchanged. Whether reads are
    /// *produced* is not checked here; that is
    /// [`RenderGraph::topological_order`]'s job, so passes may be added in
    /// any order relative to their producers.
    pub fn add_pass(&mut self, spec: PassSpec) -> Result<(), GraphError> {
        if spec.name.is_empty() {
            return Err(GraphError::EmptyPassName);
        }
        if self.contains_pass(&spec.name) {
            return Err(GraphError::DuplicatePass(spec.name.clone()));
        }
        validate_resources(&spec)?;
        self.passes.push(spec);
        Ok(())
    }

    /// Order pass names so every producer runs before its consumers.
    ///
    /// Edges run producer → consumer for each resource a pass reads that
    /// some pass writes. Reads of resources with no producer pass are
    /// satisfied by external inputs and create no edge; if a resource is
    /// both external and written by a pass, the internal producer edge
    /// still applies.
    ///
    /// Ordering uses `Kahn`'s algorithm with a deterministic tie-break:
    /// whenever several passes have all dependencies satisfied, the one
    /// inserted into the graph earliest runs first.
    ///
    /// Validation precedence: unproduced reads are reported *before*
    /// cycle detection. Passes are scanned in insertion order and reads in
    /// declaration order, and the first resource that is neither external
    /// nor written by any pass yields [`GraphError::UnproducedResource`].
    /// Only if every read is produced is the graph topologically sorted;
    /// a remaining cycle yields [`GraphError::Cycle`] with the passes that
    /// lie on a directed cycle, in insertion order.
    pub fn topological_order(&self) -> Result<Vec<String>, GraphError> {
        let written: HashSet<&str> = self
            .passes
            .iter()
            .flat_map(|pass| pass.writes.iter().map(String::as_str))
            .collect();
        for pass in &self.passes {
            for resource in &pass.reads {
                let is_external = self.externals.iter().any(|ext| ext == resource);
                if !written.contains(resource.as_str()) && !is_external {
                    return Err(GraphError::UnproducedResource {
                        pass: pass.name.clone(),
                        resource: resource.clone(),
                    });
                }
            }
        }

        let pass_count = self.passes.len();
        let mut producers: HashMap<&str, Vec<usize>> = HashMap::new();
        for (index, pass) in self.passes.iter().enumerate() {
            for resource in &pass.writes {
                producers.entry(resource.as_str()).or_default().push(index);
            }
        }

        let mut successors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); pass_count];
        let mut indegree = vec![0_usize; pass_count];
        for (consumer, pass) in self.passes.iter().enumerate() {
            for resource in &pass.reads {
                if let Some(writer_indices) = producers.get(resource.as_str()) {
                    for &producer in writer_indices {
                        if producer != consumer && successors[producer].insert(consumer) {
                            indegree[consumer] += 1;
                        }
                    }
                }
            }
        }

        let mut ready: BTreeSet<usize> = indegree
            .iter()
            .enumerate()
            .filter(|&(_, &degree)| degree == 0)
            .map(|(index, _)| index)
            .collect();
        let mut emitted = vec![false; pass_count];
        let mut ordered_indices: Vec<usize> = Vec::with_capacity(pass_count);
        while let Some(&next) = ready.iter().next() {
            ready.remove(&next);
            emitted[next] = true;
            ordered_indices.push(next);
            for &successor in &successors[next] {
                indegree[successor] -= 1;
                if indegree[successor] == 0 {
                    ready.insert(successor);
                }
            }
        }

        if ordered_indices.len() != pass_count {
            let remaining: Vec<usize> = (0..pass_count).filter(|&index| !emitted[index]).collect();
            let remaining_set: HashSet<usize> = remaining.iter().copied().collect();
            let mut cycle_nodes: Vec<usize> = remaining
                .iter()
                .copied()
                .filter(|&index| reaches_self(index, &successors, &remaining_set))
                .collect();
            if cycle_nodes.is_empty() {
                cycle_nodes = remaining;
            }
            return Err(GraphError::Cycle(
                cycle_nodes
                    .iter()
                    .map(|&index| self.passes[index].name.clone())
                    .collect(),
            ));
        }

        Ok(ordered_indices
            .iter()
            .map(|&index| self.passes[index].name.clone())
            .collect())
    }

    /// Number of passes added to the graph.
    #[must_use]
    pub const fn pass_count(&self) -> usize {
        self.passes.len()
    }

    /// Whether a pass with exactly this name (case-sensitive) exists.
    #[must_use]
    pub fn contains_pass(&self, name: &str) -> bool {
        self.passes.iter().any(|pass| pass.name == name)
    }

    /// Pass names in insertion order.
    #[must_use]
    pub fn pass_names(&self) -> Vec<&str> {
        self.passes.iter().map(|pass| pass.name.as_str()).collect()
    }
}

/// Deduplicate external names, preserving first-occurrence order and
/// dropping empty names.
fn collect_externals<I, S>(inputs: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut externals: Vec<String> = Vec::new();
    for input in inputs {
        let name = input.as_ref();
        if name.is_empty() || externals.iter().any(|known| known == name) {
            continue;
        }
        externals.push(name.to_owned());
    }
    externals
}

/// Resource-list validation for [`RenderGraph::add_pass`], steps 3–5 of
/// its documented precedence.
fn validate_resources(spec: &PassSpec) -> Result<(), GraphError> {
    for resource in &spec.reads {
        if resource.is_empty() {
            return Err(GraphError::EmptyResourceName {
                pass: spec.name.clone(),
                kind: ResourceKind::Read,
            });
        }
    }
    for resource in &spec.writes {
        if resource.is_empty() {
            return Err(GraphError::EmptyResourceName {
                pass: spec.name.clone(),
                kind: ResourceKind::Write,
            });
        }
    }

    let mut seen_reads: HashSet<&str> = HashSet::new();
    for resource in &spec.reads {
        if !seen_reads.insert(resource.as_str()) {
            return Err(GraphError::DuplicateResource {
                pass: spec.name.clone(),
                resource: resource.clone(),
                kind: ResourceKind::Read,
            });
        }
    }
    let mut seen_writes: HashSet<&str> = HashSet::new();
    for resource in &spec.writes {
        if !seen_writes.insert(resource.as_str()) {
            return Err(GraphError::DuplicateResource {
                pass: spec.name.clone(),
                resource: resource.clone(),
                kind: ResourceKind::Write,
            });
        }
    }

    for resource in &spec.reads {
        if spec.writes.contains(resource) {
            return Err(GraphError::ReadWriteSameResource {
                pass: spec.name.clone(),
                resource: resource.clone(),
            });
        }
    }
    Ok(())
}

/// Whether `start` can reach itself through successors restricted to
/// `remaining` — i.e. whether it lies on a directed cycle. Depth-first
/// search per candidate; the seed graph is small and correctness of the
/// diagnostic matters more than asymptotics here.
fn reaches_self(start: usize, successors: &[BTreeSet<usize>], remaining: &HashSet<usize>) -> bool {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = successors[start]
        .iter()
        .copied()
        .filter(|index| remaining.contains(index))
        .collect();
    while let Some(node) = stack.pop() {
        if node == start {
            return true;
        }
        if visited.insert(node) {
            stack.extend(
                successors[node]
                    .iter()
                    .copied()
                    .filter(|index| remaining.contains(index)),
            );
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph_with(passes: &[PassSpec]) -> RenderGraph {
        let mut graph = RenderGraph::new(&[]);
        for pass in passes {
            graph.add_pass(pass.clone()).unwrap();
        }
        graph
    }

    #[test]
    fn builder_accumulates_and_getters_expose_declaration_order() {
        let spec = PassSpec::new("p")
            .reads(["a"])
            .reads(["b", "c"])
            .writes(vec!["out".to_string()]);
        assert_eq!(spec.name(), "p");
        assert_eq!(spec.read_resources(), ["a", "b", "c"]);
        assert_eq!(spec.write_resources(), ["out"]);
    }

    #[test]
    fn builder_accepts_resource_decl_values() {
        let spec = PassSpec::new("p").reads([ResourceDecl::new("tex")]);
        assert_eq!(spec.read_resources(), ["tex"]);
    }

    #[test]
    fn resource_decl_conversions_round_trip() {
        let decl = ResourceDecl::new("scene_color");
        assert_eq!(decl.name(), "scene_color");
        assert_eq!(decl.to_string(), "scene_color");
        assert_eq!(String::from(&decl), "scene_color");
        assert_eq!(decl.into_name(), "scene_color");
        assert_eq!(ResourceDecl::from("x").name(), "x");
    }

    #[test]
    fn empty_pass_name_rejected_and_graph_unchanged() {
        let mut graph = RenderGraph::new(&[]);
        let err = graph.add_pass(PassSpec::new("")).unwrap_err();
        assert_eq!(err, GraphError::EmptyPassName);
        assert_eq!(graph.pass_count(), 0);
    }

    #[test]
    fn duplicate_write_entry_rejected_with_write_kind() {
        let mut graph = RenderGraph::new(&[]);
        let err = graph
            .add_pass(PassSpec::new("p").writes(["x", "y", "x"]))
            .unwrap_err();
        assert_eq!(
            err,
            GraphError::DuplicateResource {
                pass: "p".to_string(),
                resource: "x".to_string(),
                kind: ResourceKind::Write,
            }
        );
        assert_eq!(graph.pass_count(), 0);
    }

    #[test]
    fn duplicate_read_across_builder_calls_rejected() {
        let mut graph = RenderGraph::new(&[]);
        let spec = PassSpec::new("p").reads(["x"]).reads(["x"]);
        let err = graph.add_pass(spec).unwrap_err();
        assert_eq!(
            err,
            GraphError::DuplicateResource {
                pass: "p".to_string(),
                resource: "x".to_string(),
                kind: ResourceKind::Read,
            }
        );
    }

    #[test]
    fn empty_resource_name_rejected_with_kind() {
        let mut graph = RenderGraph::new(&[]);
        let err = graph.add_pass(PassSpec::new("p").writes([""])).unwrap_err();
        assert_eq!(
            err,
            GraphError::EmptyResourceName {
                pass: "p".to_string(),
                kind: ResourceKind::Write,
            }
        );
    }

    #[test]
    fn add_pass_precedence_duplicate_pass_beats_resource_errors() {
        let mut graph = graph_with(&[PassSpec::new("p")]);
        // Both a duplicate pass name and a duplicated read entry: the
        // duplicate pass error must win per the documented precedence.
        let err = graph
            .add_pass(PassSpec::new("p").reads(["x", "x"]))
            .unwrap_err();
        assert_eq!(err, GraphError::DuplicatePass("p".to_string()));
    }

    #[test]
    fn unproduced_read_checked_before_cycle_detection() {
        // `a`/`b` form a cycle and `c` reads an unproduced resource. The
        // unproduced error must win over the cycle error.
        let graph = graph_with(&[
            PassSpec::new("a").reads(["from_b"]).writes(["from_a"]),
            PassSpec::new("b").reads(["from_a"]).writes(["from_b"]),
            PassSpec::new("c").reads(["missing"]),
        ]);
        let err = graph.topological_order().unwrap_err();
        assert_eq!(
            err,
            GraphError::UnproducedResource {
                pass: "c".to_string(),
                resource: "missing".to_string(),
            }
        );
    }

    #[test]
    fn unproduced_reports_first_in_insertion_then_declaration_order() {
        let graph =
            graph_with(&[PassSpec::new("later").reads(["first_missing", "second_missing"])]);
        let err = graph.topological_order().unwrap_err();
        assert_eq!(
            err,
            GraphError::UnproducedResource {
                pass: "later".to_string(),
                resource: "first_missing".to_string(),
            }
        );
    }

    #[test]
    fn cycle_report_excludes_downstream_dependents() {
        let graph = graph_with(&[
            PassSpec::new("a").reads(["from_b"]).writes(["from_a"]),
            PassSpec::new("b").reads(["from_a"]).writes(["from_b"]),
            PassSpec::new("downstream")
                .reads(["from_a"])
                .writes(["final"]),
        ]);
        let err = graph.topological_order().unwrap_err();
        assert_eq!(
            err,
            GraphError::Cycle(vec!["a".to_string(), "b".to_string()])
        );
    }

    #[test]
    fn external_inputs_deduplicated_and_empty_filtered() {
        let graph = RenderGraph::with_external_inputs(["swapchain", "", "swapchain", "input"]);
        assert_eq!(graph.external_inputs(), ["swapchain", "input"]);
        let sliced = RenderGraph::new(&["a", "a", ""]);
        assert_eq!(sliced.external_inputs(), ["a"]);
    }

    #[test]
    fn multiple_producers_both_precede_reader() {
        let graph = graph_with(&[
            PassSpec::new("writer_one").writes(["shared"]),
            PassSpec::new("writer_two").writes(["shared"]),
            PassSpec::new("reader").reads(["shared"]),
        ]);
        assert_eq!(
            graph.topological_order().unwrap(),
            ["writer_one", "writer_two", "reader"]
        );
    }

    #[test]
    fn internal_producer_edge_applies_even_when_resource_is_external() {
        let mut graph = RenderGraph::new(&["shared"]);
        graph
            .add_pass(PassSpec::new("reader").reads(["shared"]))
            .unwrap();
        graph
            .add_pass(PassSpec::new("writer").writes(["shared"]))
            .unwrap();
        assert_eq!(graph.topological_order().unwrap(), ["writer", "reader"]);
    }

    #[test]
    fn error_display_names_pass_and_resource() {
        let err = GraphError::UnproducedResource {
            pass: "present".to_string(),
            resource: "scene_color".to_string(),
        };
        let text = err.to_string();
        assert!(text.contains("present"), "{text}");
        assert!(text.contains("scene_color"), "{text}");
        assert_eq!(ResourceKind::Read.to_string(), "read");
        assert_eq!(ResourceKind::Write.to_string(), "write");
    }

    #[test]
    fn same_resource_written_by_two_consumers_dedupes_edges() {
        // `join` reads two resources from the same producer; the producer
        // edge must be counted once or `join` would never become ready.
        let graph = graph_with(&[
            PassSpec::new("join").reads(["x", "y"]).writes(["z"]),
            PassSpec::new("source").writes(["x", "y"]),
        ]);
        assert_eq!(graph.topological_order().unwrap(), ["source", "join"]);
    }
}
