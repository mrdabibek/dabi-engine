//! AI-game-builder sample (Tier-6 application library): a
//! deterministic, headless, offline run of the `dabi_ai_protocol`
//! multi-turn host loop ([`AiRunner`]) that builds a tiny shooter
//! arena scene and writes it out as a scaffolded Dabi project.
//!
//! # What it demonstrates
//!
//! * The real [`AiRunner`] loop over the real
//!   [`default_catalog`](dabi_ai_protocol::default_catalog):
//!   `scene.plan` (stage-only) proposes a plan,
//!   `transaction.apply` (local mutation) commits it, and a final
//!   empty provider round completes the run under small
//!   [`RunnerLimits`].
//! * Approval wiring through [`ProposalApprover`]:
//!   [`ApprovalChoice::ApproveMutations`] approves every risk up to
//!   and including `LocalMutation` (the in-sample analogue of a user
//!   granting task-scoped mutation consent); anything higher is
//!   rejected. [`ApprovalChoice::RejectAll`] rejects everything.
//! * A recording [`ToolExecutor`] that really applies approved work:
//!   `scene.plan` validates and stages the operation subset below,
//!   and `transaction.apply` builds `dabi_commands` commands and
//!   commits them through a [`CommandJournal`] against the in-memory
//!   scene — the headless analogue of the editor bridge applying an
//!   approved transaction to the live scene.
//! * Manual project scaffolding mirroring `dabi new`'s file layout
//!   (`<name>.dabiproject` + `scenes/main.dabiscene`) without a
//!   `dabi_cli` dependency: the manifest is the canonical
//!   `dabi_scene_types::ProjectManifest` serialized with
//!   `serde_json`, and the scene is written with
//!   `dabi_scene::save_scene_file`, then reloaded and compared.
//!
//! # Stub provider honesty
//!
//! There is **no network and no LLM** in this sample. The provider
//! is an in-sample scripted stub (mirroring the explicitly-labeled
//! `StubProvider` test double in
//! `crates/dabi_ai_protocol/tests/runner_loop.rs`): it replays a
//! fixed queue of rounds, records every request it receives, and
//! reports fixed usage. The `provider-ureq` feature of
//! `dabi_ai_protocol` (the real OpenAI-compatible client) is
//! deliberately **not** enabled here, so the sample stays offline
//! and deterministic. A real host would swap the stub for
//! `OpenAiCompatibleProvider` and the sample approver for an
//! interactive bridge; the runner, catalog, executor, and journal
//! path would not change.
//!
//! # Mutation subset (explicit limits)
//!
//! The executor interprets exactly two operation shapes inside
//! `scene.plan`'s `operations` array (at most 16 operations):
//!
//! * `add_node` op: `name`, `mesh: "cube"`, `translation`, plus
//!   optional `scale` and `rotation_xyzw` — appends a node bound to
//!   the starter cube mesh. The `"cube"` token resolves to the mesh
//!   named `StarterCube` in the starter scene. `scale` defaults to
//!   `[1, 1, 1]`, `rotation_xyzw` to the identity quaternion.
//! * `set_translation` op: `node`, `translation` — sets the
//!   translation of the first node with that name.
//!
//! Anything else (unknown op, unknown field, wrong shape,
//! non-finite numbers) is rejected at plan-staging time. No other
//! catalog tool mutates this scene: `transaction.preview` validates
//! and counts operations without mutating, `transaction.undo` undoes
//! via the journal, and every other tool is reported unsupported by
//! the executor instead of being faked.
//!
//! # Atomicity
//!
//! The scaffold is written only after the runner reports
//! [`RunnerOutcome::Completed`]. Budget exhaustion, cancellation,
//! provider/runner errors, and a non-empty target directory return
//! `Err` before anything is created or written.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, ApprovalDecision, CancellationToken,
    ChatMessage, ChatRole, ModelConfig, ProposalApprover, ProtocolError, ProviderCapabilities,
    RunnerLimits, RunnerOutcome, ToolCall, ToolExecutor, ToolProposal, ToolResult, ToolRisk,
    ToolSpec, UsageReport,
};
use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_commands::{CommandContext, CommandJournal, DynCommand, Permission, Transaction, doc_mut};
use serde_json::{Value, json};

/// Exact user request sent to the (stub) provider.
pub const USER_REQUEST: &str = "build a tiny shooter arena scene: ground cube and two target cubes";

/// Maximum number of operations accepted in one staged plan.
pub const MAX_OPERATIONS: usize = 16;

/// Which in-sample approver [`run_builder`] consults for every
/// staged proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApprovalChoice {
    /// Approve `ReadOnly`, `StageOnly`, and `LocalMutation`
    /// proposals (task-scoped mutation consent); reject everything
    /// higher.
    ApproveMutations,
    /// Reject every proposal. The executor is never called and the
    /// final scene stays the starter scene.
    RejectAll,
}

/// Which scripted stub-provider behaviour [`run_builder`] drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderScript {
    /// The arena-building script: `scene.plan`, then
    /// `transaction.apply`, then an implicit empty round completes.
    Happy,
    /// The first provider round fails with a transport error
    /// (the malformed-turn path).
    Malformed,
    /// The first round proposes a tool that is not in the catalog
    /// (the runner validation path).
    UnknownTool,
}

/// Everything [`run_builder`] needs. Construct with
/// [`BuilderConfig::new`] and override fields as needed.
#[derive(Clone, Debug)]
pub struct BuilderConfig {
    /// Project directory to scaffold (created only on success;
    /// must be missing or an empty directory).
    pub out_dir: PathBuf,
    /// In-sample approval policy for this run.
    pub approver: ApprovalChoice,
    /// Runner budgets (default: 6 iterations, 8 tool calls,
    /// unlimited tokens).
    pub limits: RunnerLimits,
    /// Scripted stub-provider behaviour.
    pub script: ProviderScript,
}

impl BuilderConfig {
    /// A config scaffolding into `out_dir` with mutations approved
    /// and the happy stub script.
    #[must_use]
    pub fn new(out_dir: impl Into<PathBuf>) -> Self {
        Self {
            out_dir: out_dir.into(),
            approver: ApprovalChoice::ApproveMutations,
            limits: RunnerLimits {
                max_iterations: 6,
                max_tool_calls: 8,
                max_total_tokens: 0,
            },
            script: ProviderScript::Happy,
        }
    }
}

/// Outcome of one successful [`run_builder`] call (the runner
/// completed; see the module docs for the atomicity contract).
#[derive(Clone, Debug, PartialEq)]
pub struct BuilderReport {
    /// The exact user request that was sent.
    pub request: String,
    /// Runner outcome label (`"Completed"` — every other outcome is
    /// an `Err` from [`run_builder`]).
    pub outcome: String,
    /// Accumulated usage reported by the stub provider.
    pub usage: UsageReport,
    /// Number of `AiEvent`s the runner emitted to the host sink.
    pub event_count: usize,
    /// Every call the executor received, in execution order.
    pub executed_calls: Vec<ToolCall>,
    /// `(call_id, risk)` for every proposal the approver decided.
    pub approver_consulted: Vec<(String, ToolRisk)>,
    /// Number of journal commands applied by `transaction.apply`
    /// (`0` when the approver rejected the mutation path).
    pub applied_mutations: usize,
    /// Journal revision after the run.
    pub journal_revision: u64,
    /// Number of requests the stub provider recorded.
    pub provider_requests: usize,
    /// The final scene (starter scene plus applied mutations).
    pub final_scene: CanonicalScene,
    /// Project directory written.
    pub out_dir: PathBuf,
    /// Manifest file written (`<out_dir>/<name>.dabiproject`).
    pub manifest_path: PathBuf,
    /// Scene file written (`<out_dir>/scenes/main.dabiscene`).
    pub scene_path: PathBuf,
}

/// Starter scene: one unit cube mesh + its node, mirroring
/// `dabi_cli::starter_scene` (read as reference; this sample does
/// not depend on the Tier-6 `dabi_cli` crate). Bounds are ±0.5 m.
#[must_use]
pub fn starter_scene() -> CanonicalScene {
    // (face normal, 4 corners CCW seen from outside, half-extent 0.5)
    let h = 0.5_f32;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [[h, -h, -h], [h, h, -h], [h, h, h], [h, -h, h]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-h, -h, h], [-h, h, h], [-h, h, -h], [-h, -h, -h]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-h, h, -h], [-h, h, h], [h, h, h], [h, h, -h]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-h, -h, h], [-h, -h, -h], [h, -h, -h], [h, -h, h]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[-h, -h, h], [-h, -h, h], [h, -h, h], [-h, h, h]],
        ),
        (
            [0.0, 0.0, -1.0],
            [[h, -h, -h], [-h, -h, -h], [h, h, -h], [h, h, -h]],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (face_index, (normal, corners)) in faces.iter().enumerate() {
        // face_index < 6 by construction (fixed array), cast cannot truncate.
        #[allow(clippy::cast_possible_truncation)]
        let base = (face_index * 4) as u32;
        positions.extend(corners.iter().copied());
        normals.extend(std::iter::repeat_n(*normal, 4));
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    let mesh = MeshData {
        name: "StarterCube".to_owned(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    };
    let node = NodeData {
        name: "StarterCube".to_owned(),
        mesh: Some(0),
        ..NodeData::default()
    };
    CanonicalScene {
        name: "main".to_owned(),
        nodes: vec![node],
        meshes: vec![mesh],
        materials: Vec::<MaterialData>::new(),
        ..CanonicalScene::default()
    }
}

/// The happy-path operation subset, in application order. This is
/// the only script the default provider replays.
#[must_use]
pub fn arena_operations() -> Value {
    json!([
        {"op": "add_node", "name": "Ground", "mesh": "cube",
         "translation": [0.0, -0.25, 0.0], "scale": [12.0, 0.5, 12.0]},
        {"op": "add_node", "name": "TargetA", "mesh": "cube",
         "translation": [-2.0, 1.0, -3.0], "scale": [0.5, 0.5, 0.5]},
        {"op": "add_node", "name": "TargetB", "mesh": "cube",
         "translation": [2.0, 1.0, -3.0], "scale": [0.5, 0.5, 0.5]},
        {"op": "set_translation", "node": "StarterCube",
         "translation": [0.0, 1.0, 0.0]},
    ])
}

/// The happy-path provider rounds: stage the arena plan, apply it,
/// then stop proposing (the exhausted script's empty round
/// completes the run).
#[must_use]
pub fn happy_rounds() -> Vec<Vec<ToolCall>> {
    vec![
        vec![ToolCall {
            id: "call-1".to_owned(),
            tool: "scene.plan".to_owned(),
            arguments: json!({
                "operations": arena_operations(),
                "description": "tiny shooter arena",
            }),
        }],
        vec![ToolCall {
            id: "call-2".to_owned(),
            tool: "transaction.apply".to_owned(),
            arguments: json!({"plan_id": "plan-1", "base_revision": 0}),
        }],
    ]
}

/// In-sample scripted stub provider (explicitly a stub: no network,
/// no LLM). Replays a fixed queue of rounds, records every request,
/// and reports fixed per-round usage. Mirrors the `StubProvider`
/// test double in `crates/dabi_ai_protocol/tests/runner_loop.rs`.
#[derive(Debug)]
pub struct ScriptedStubProvider {
    rounds: VecDeque<Vec<ToolCall>>,
    requests: Vec<AiRunRequest>,
    malformed: bool,
}

impl ScriptedStubProvider {
    /// A stub replaying `rounds` (empty rounds once exhausted).
    #[must_use]
    pub fn new(rounds: Vec<Vec<ToolCall>>) -> Self {
        Self {
            rounds: rounds.into(),
            requests: Vec::new(),
            malformed: false,
        }
    }

    /// A stub whose first round fails as a malformed provider turn.
    #[must_use]
    pub fn malformed() -> Self {
        Self {
            rounds: VecDeque::new(),
            requests: Vec::new(),
            malformed: true,
        }
    }

    /// Number of requests recorded so far.
    #[must_use]
    pub fn request_count(&self) -> usize {
        self.requests.len()
    }
}

impl AiProvider for ScriptedStubProvider {
    fn id(&self) -> &'static str {
        "ai_game_builder-stub"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: false,
            tool_calling: true,
            structured_output: false,
            vision: false,
            max_context_tokens: 8192,
        }
    }

    fn run(
        &mut self,
        req: &AiRunRequest,
        _cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<UsageReport, ProtocolError> {
        self.requests.push(req.clone());
        if self.malformed {
            return Err(ProtocolError::ProviderTransport(
                "stub malformed turn: garbage response body".to_owned(),
            ));
        }
        let round = self.rounds.pop_front().unwrap_or_default();
        let tool_calls = u32::try_from(round.len()).unwrap_or(u32::MAX);
        for proposed in round {
            events(AiEvent::ToolProposed { call: proposed });
        }
        Ok(UsageReport {
            prompt_tokens: 24,
            completion_tokens: 9,
            tool_calls,
            estimated_cost_usd: None,
        })
    }
}

/// In-sample approver: records every consultation and decides from
/// the [`ApprovalChoice`] (see its docs for the exact rule).
#[derive(Debug)]
pub struct SampleApprover {
    choice: ApprovalChoice,
    consulted: Vec<(String, ToolRisk)>,
}

impl SampleApprover {
    /// An approver following `choice`.
    #[must_use]
    pub const fn new(choice: ApprovalChoice) -> Self {
        Self {
            choice,
            consulted: Vec::new(),
        }
    }

    /// `(call_id, risk)` of every proposal consulted so far.
    #[must_use]
    pub fn consulted(&self) -> &[(String, ToolRisk)] {
        &self.consulted
    }
}

impl ProposalApprover for SampleApprover {
    fn decide(&mut self, proposal: &ToolProposal) -> ApprovalDecision {
        self.consulted
            .push((proposal.call.id.clone(), proposal.risk));
        match self.choice {
            ApprovalChoice::RejectAll => ApprovalDecision::Reject,
            ApprovalChoice::ApproveMutations => {
                if proposal.risk.severity() <= ToolRisk::LocalMutation.severity() {
                    ApprovalDecision::Approve
                } else {
                    ApprovalDecision::Reject
                }
            }
        }
    }
}

/// One validated operation from the documented subset.
#[derive(Clone, Debug, PartialEq)]
enum ParsedOp {
    AddNode {
        name: String,
        mesh_index: usize,
        translation: [f32; 3],
        rotation_xyzw: [f32; 4],
        scale: [f32; 3],
    },
    SetTranslation {
        node_name: String,
        translation: [f32; 3],
    },
}

fn finite_f32(value: &Value) -> Option<f32> {
    let number = value.as_f64()?;
    // f64 -> f32 narrowing: overflow becomes +/-inf and is rejected
    // by the finiteness check below.
    #[allow(clippy::cast_possible_truncation)]
    let converted = number as f32;
    converted.is_finite().then_some(converted)
}

fn vec3_from_json(value: &Value) -> Option<[f32; 3]> {
    let items = value.as_array()?;
    if items.len() != 3 {
        return None;
    }
    Some([
        finite_f32(&items[0])?,
        finite_f32(&items[1])?,
        finite_f32(&items[2])?,
    ])
}

fn vec4_from_json(value: &Value) -> Option<[f32; 4]> {
    let items = value.as_array()?;
    if items.len() != 4 {
        return None;
    }
    Some([
        finite_f32(&items[0])?,
        finite_f32(&items[1])?,
        finite_f32(&items[2])?,
        finite_f32(&items[3])?,
    ])
}

fn reject_unknown_fields(
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unknown operation field {key:?}"));
        }
    }
    Ok(())
}

/// Validate `value` (the `operations` argument) against the
/// documented subset and parse it. `cube_mesh_index` is the index
/// the `"cube"` token resolved to in the current scene.
fn parse_operations(value: &Value, cube_mesh_index: usize) -> Result<Vec<ParsedOp>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| "operations must be an array".to_owned())?;
    if items.len() > MAX_OPERATIONS {
        return Err(format!(
            "operations has {} entries, exceeding the sample limit of {MAX_OPERATIONS}",
            items.len()
        ));
    }
    let mut parsed = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("operation {index} must be an object"))?;
        let op = obj
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("operation {index} needs a string \"op\""))?;
        match op {
            "add_node" => {
                reject_unknown_fields(
                    obj,
                    &[
                        "op",
                        "name",
                        "mesh",
                        "translation",
                        "scale",
                        "rotation_xyzw",
                    ],
                )?;
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| format!("operation {index} needs a non-empty \"name\""))?;
                let mesh = obj.get("mesh").and_then(Value::as_str).unwrap_or("cube");
                if mesh != "cube" {
                    return Err(format!(
                        "operation {index}: unsupported mesh token {mesh:?} (only \"cube\" is in the sample subset)"
                    ));
                }
                let translation =
                    obj.get("translation")
                        .and_then(vec3_from_json)
                        .ok_or_else(|| {
                            format!("operation {index} needs a finite \"translation\" [x, y, z]")
                        })?;
                let scale = match obj.get("scale") {
                    None => [1.0, 1.0, 1.0],
                    Some(raw) => vec3_from_json(raw).ok_or_else(|| {
                        format!("operation {index} \"scale\" must be finite [x, y, z]")
                    })?,
                };
                let rotation_xyzw = match obj.get("rotation_xyzw") {
                    None => [0.0, 0.0, 0.0, 1.0],
                    Some(raw) => vec4_from_json(raw).ok_or_else(|| {
                        format!("operation {index} \"rotation_xyzw\" must be finite [x, y, z, w]")
                    })?,
                };
                parsed.push(ParsedOp::AddNode {
                    name: name.to_owned(),
                    mesh_index: cube_mesh_index,
                    translation,
                    rotation_xyzw,
                    scale,
                });
            }
            "set_translation" => {
                reject_unknown_fields(obj, &["op", "node", "translation"])?;
                let node_name = obj
                    .get("node")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| format!("operation {index} needs a non-empty \"node\""))?;
                let translation =
                    obj.get("translation")
                        .and_then(vec3_from_json)
                        .ok_or_else(|| {
                            format!("operation {index} needs a finite \"translation\" [x, y, z]")
                        })?;
                parsed.push(ParsedOp::SetTranslation {
                    node_name: node_name.to_owned(),
                    translation,
                });
            }
            other => {
                return Err(format!(
                    "operation {index}: unsupported op {other:?} (sample subset is add_node / set_translation)"
                ));
            }
        }
    }
    Ok(parsed)
}

/// `add_node` as a `dabi_commands` command: appends the node on
/// apply, removes it (by recorded index, name-checked) on revert.
struct AddNodeCommand {
    command_name: String,
    node: NodeData,
    applied_index: Option<usize>,
}

impl DynCommand for AddNodeCommand {
    fn name(&self) -> &str {
        &self.command_name
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        if scene.nodes.iter().any(|node| node.name == self.node.name) {
            return Err(format!("duplicate node name {:?}", self.node.name));
        }
        scene.nodes.push(self.node.clone());
        self.applied_index = Some(scene.nodes.len() - 1);
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, _ctx: &CommandContext) -> Result<(), String> {
        let index = self
            .applied_index
            .ok_or_else(|| "add_node command was never applied".to_owned())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        match scene.nodes.get(index) {
            Some(node) if node.name == self.node.name => {
                scene.nodes.remove(index);
                self.applied_index = None;
                Ok(())
            }
            _ => Err(format!(
                "cannot revert add_node {:?}: node at index {index} is not the appended node",
                self.node.name
            )),
        }
    }
}

/// `set_translation` as a `dabi_commands` command: records the old
/// translation on apply so revert restores it exactly.
struct SetTranslationCommand {
    command_name: String,
    node_name: String,
    translation: [f32; 3],
    old_translation: Option<[f32; 3]>,
}

impl DynCommand for SetTranslationCommand {
    fn name(&self) -> &str {
        &self.command_name
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|e| e.to_string())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        let node = scene
            .nodes
            .iter_mut()
            .find(|node| node.name == self.node_name)
            .ok_or_else(|| format!("no node named {:?}", self.node_name))?;
        self.old_translation = Some(node.translation);
        node.translation = self.translation;
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, _ctx: &CommandContext) -> Result<(), String> {
        let old = self
            .old_translation
            .ok_or_else(|| "set_translation command was never applied".to_owned())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        let node = scene
            .nodes
            .iter_mut()
            .find(|node| node.name == self.node_name)
            .ok_or_else(|| format!("no node named {:?}", self.node_name))?;
        node.translation = old;
        self.old_translation = None;
        Ok(())
    }
}

fn command_box(op: &ParsedOp) -> Box<dyn DynCommand> {
    match op {
        ParsedOp::AddNode {
            name,
            mesh_index,
            translation,
            rotation_xyzw,
            scale,
        } => Box::new(AddNodeCommand {
            command_name: format!("scene.add_node:{name}"),
            node: NodeData {
                name: name.clone(),
                translation: *translation,
                rotation_xyzw: *rotation_xyzw,
                scale: *scale,
                mesh: Some(*mesh_index),
                ..NodeData::default()
            },
            applied_index: None,
        }),
        ParsedOp::SetTranslation {
            node_name,
            translation,
        } => Box::new(SetTranslationCommand {
            command_name: format!("scene.set_translation:{node_name}"),
            node_name: node_name.clone(),
            translation: *translation,
            old_translation: None,
        }),
    }
}

/// A plan staged by `scene.plan`, awaiting `transaction.apply`.
struct StoredPlan {
    plan_id: String,
    base_revision: u64,
    operations: Vec<ParsedOp>,
}

/// Recording executor: journals approved `scene.plan` /
/// `transaction.apply` work against the in-memory scene and refuses
/// every other tool honestly.
struct JournalExecutor {
    scene: CanonicalScene,
    journal: CommandJournal,
    pending: Option<StoredPlan>,
    next_plan_number: u64,
    calls: Vec<ToolCall>,
    applied_mutations: usize,
}

impl JournalExecutor {
    fn new(scene: CanonicalScene) -> Self {
        Self {
            scene,
            journal: CommandJournal::new(16),
            pending: None,
            next_plan_number: 1,
            calls: Vec::new(),
            applied_mutations: 0,
        }
    }

    fn cube_mesh_index(&self) -> Result<usize, ProtocolError> {
        self.scene
            .meshes
            .iter()
            .position(|mesh| mesh.name == "StarterCube")
            .ok_or_else(|| {
                ProtocolError::InvalidArguments(
                    "starter scene has no StarterCube mesh to bind \"cube\" to".to_owned(),
                )
            })
    }

    fn stage_plan(&mut self, call: &ToolCall) -> Result<ToolResult, ProtocolError> {
        if self.pending.is_some() {
            return Err(ProtocolError::InvalidArguments(
                "a plan is already staged; apply it before staging another".to_owned(),
            ));
        }
        let raw = call.arguments.get("operations").ok_or_else(|| {
            ProtocolError::InvalidArguments("scene.plan needs an \"operations\" array".to_owned())
        })?;
        let cube_mesh_index = self.cube_mesh_index()?;
        let operations =
            parse_operations(raw, cube_mesh_index).map_err(ProtocolError::InvalidArguments)?;
        let plan_id = format!("plan-{}", self.next_plan_number);
        self.next_plan_number += 1;
        let base_revision = self.journal.revision().0;
        self.pending = Some(StoredPlan {
            plan_id: plan_id.clone(),
            base_revision,
            operations,
        });
        Ok(ok_result(
            call,
            json!({"plan_id": plan_id, "base_revision": base_revision}),
        ))
    }

    fn apply_plan(&mut self, call: &ToolCall) -> Result<ToolResult, ProtocolError> {
        let plan_id = call
            .arguments
            .get("plan_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ProtocolError::InvalidArguments(
                    "transaction.apply needs a string \"plan_id\"".to_owned(),
                )
            })?;
        let base_revision = call
            .arguments
            .get("base_revision")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                ProtocolError::InvalidArguments(
                    "transaction.apply needs an integer \"base_revision\"".to_owned(),
                )
            })?;
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| ProtocolError::InvalidArguments("no staged plan to apply".to_owned()))?;
        if pending.plan_id != plan_id {
            return Err(ProtocolError::InvalidArguments(format!(
                "plan_id {plan_id:?} does not match the staged plan {:?}",
                pending.plan_id
            )));
        }
        if pending.base_revision != base_revision || base_revision != self.journal.revision().0 {
            return Err(ProtocolError::InvalidArguments(format!(
                "stale plan: base_revision {base_revision} != journal revision {}",
                self.journal.revision().0
            )));
        }
        let Some(staged) = self.pending.take() else {
            return Err(ProtocolError::InvalidArguments(
                "no staged plan to apply".to_owned(),
            ));
        };
        let mut txn = Transaction::new(
            format!("ai_game_builder: apply {}", staged.plan_id),
            self.journal.revision(),
        );
        for op in &staged.operations {
            txn = txn.push(command_box(op));
        }
        let receipt = self
            .journal
            .execute(&mut self.scene, txn, Permission::Write)
            .map_err(|e| {
                ProtocolError::ProviderTransport(format!("executor: journal execute failed: {e}"))
            })?;
        self.applied_mutations += receipt.applied;
        Ok(ok_result(
            call,
            json!({"revision": receipt.revision_after.0}),
        ))
    }

    fn undo_last(&mut self, call: &ToolCall) -> Result<ToolResult, ProtocolError> {
        let receipt = self.journal.undo(&mut self.scene).map_err(|e| {
            ProtocolError::ProviderTransport(format!("executor: journal undo failed: {e}"))
        })?;
        match receipt {
            Some(receipt) => {
                self.applied_mutations = self.applied_mutations.saturating_sub(receipt.applied);
                Ok(ok_result(
                    call,
                    json!({"revision": receipt.revision_after.0}),
                ))
            }
            None => Err(ProtocolError::InvalidArguments(
                "nothing to undo".to_owned(),
            )),
        }
    }
}

fn ok_result(call: &ToolCall, output: Value) -> ToolResult {
    ToolResult {
        call_id: call.id.clone(),
        ok: true,
        output,
        error: None,
    }
}

impl ToolExecutor for JournalExecutor {
    fn execute(&mut self, call: &ToolCall, _spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        self.calls.push(call.clone());
        match call.tool.as_str() {
            "scene.plan" => self.stage_plan(call),
            "transaction.preview" => {
                let raw = call.arguments.get("operations").ok_or_else(|| {
                    ProtocolError::InvalidArguments(
                        "transaction.preview needs an \"operations\" array".to_owned(),
                    )
                })?;
                let cube_mesh_index = self.cube_mesh_index()?;
                let operations = parse_operations(raw, cube_mesh_index)
                    .map_err(ProtocolError::InvalidArguments)?;
                let len = u64::try_from(operations.len()).unwrap_or(u64::MAX);
                Ok(ok_result(
                    call,
                    json!({
                        "diff": {"operations": len},
                        "base_revision": self.journal.revision().0,
                    }),
                ))
            }
            "transaction.apply" => self.apply_plan(call),
            "transaction.undo" => self.undo_last(call),
            other => Err(ProtocolError::InvalidArguments(format!(
                "unsupported tool in ai_game_builder sample executor: {other}"
            ))),
        }
    }
}

fn build_provider(script: ProviderScript) -> ScriptedStubProvider {
    match script {
        ProviderScript::Happy => ScriptedStubProvider::new(happy_rounds()),
        ProviderScript::Malformed => ScriptedStubProvider::malformed(),
        ProviderScript::UnknownTool => ScriptedStubProvider::new(vec![vec![ToolCall {
            id: "call-1".to_owned(),
            tool: "nope.nope".to_owned(),
            arguments: json!({}),
        }]]),
    }
}

/// Project name for an output directory, mirroring
/// `dabi_cli::project_name_for_dir`: the directory's `file_name`,
/// or `"ai_game_builder_project"` when it has none (`/`, `.`).
#[must_use]
pub fn project_name_for_dir(dir: &Path) -> String {
    dir.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty() && name != "." && name != "..")
        .unwrap_or_else(|| "ai_game_builder_project".to_owned())
}

fn ensure_target_available(dir: &Path) -> Result<(), String> {
    if dir.exists() {
        if !dir.is_dir() {
            return Err(format!(
                "target path exists and is not a directory: {}",
                dir.display()
            ));
        }
        let mut entries = std::fs::read_dir(dir)
            .map_err(|error| format!("failed to read {}: {error}", dir.display()))?;
        if entries.next().is_some() {
            return Err("target directory exists and is not empty".to_owned());
        }
    }
    Ok(())
}

/// Write the scaffold (`<name>.dabiproject` + `scenes/main.dabiscene`)
/// and reload-validate it against `scene`. Called only after the
/// runner completed.
fn write_scaffold(out_dir: &Path, scene: &CanonicalScene) -> Result<(PathBuf, PathBuf), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|error| format!("failed to create directory {}: {error}", out_dir.display()))?;
    let name = project_name_for_dir(out_dir);
    let manifest = dabi_scene_types::ProjectManifest {
        name: name.clone(),
        format_version: dabi_scene_types::PROJECT_FORMAT_VERSION,
        engine_version: "0.1.0".to_owned(),
        start_scene: "scenes/main.dabiscene".to_owned(),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|error| format!("failed to serialize project manifest: {error}"))?;
    let manifest_path = out_dir.join(format!("{name}.dabiproject"));
    std::fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|error| format!("failed to write {}: {error}", manifest_path.display()))?;

    let scenes_dir = out_dir.join("scenes");
    std::fs::create_dir_all(&scenes_dir).map_err(|error| {
        format!(
            "failed to create directory {}: {error}",
            scenes_dir.display()
        )
    })?;
    let scene_path = scenes_dir.join("main.dabiscene");
    let envelope = dabi_scene_types::SceneFile::new(scene.clone());
    dabi_scene::save_scene_file(&scene_path, &envelope)
        .map_err(|error| format!("failed to save {}: {error}", scene_path.display()))?;

    // Reload-validate: manifest discovery + scene round-trip must
    // reproduce exactly what was written.
    let (loaded_manifest, start_scene) = dabi_scene::load_project_manifest(out_dir)
        .map_err(|error| format!("reload manifest failed: {error}"))?;
    if loaded_manifest != manifest || start_scene != scene_path {
        return Err("reload manifest mismatch: written manifest did not round-trip".to_owned());
    }
    let reloaded = dabi_scene::load_scene(&scene_path)
        .map_err(|error| format!("reload scene failed: {error}"))?;
    if reloaded != *scene {
        return Err("reload scene mismatch: written scene did not round-trip".to_owned());
    }
    Ok((manifest_path, scene_path))
}

/// Run the full sample: scripted stub provider ⇄ [`AiRunner`] ⇄
/// recording journal executor, then scaffold the resulting project
/// into `config.out_dir`.
///
/// # Errors
///
/// Returns `Err` (never panics, nothing written) when the target
/// directory is non-empty/not a directory, when the runner returns
/// an error (provider transport failure, catalog validation), or
/// when the run does not complete (budget exhaustion /
// cancellation). A completed run whose approvals rejected the
/// mutation path is `Ok` with `applied_mutations == 0` and the
/// starter scene written.
pub fn run_builder(config: &BuilderConfig) -> Result<BuilderReport, String> {
    ensure_target_available(&config.out_dir)?;

    let mut runner = AiRunner::new(dabi_ai_protocol::default_catalog());
    let mut provider = build_provider(config.script);
    let mut executor = JournalExecutor::new(starter_scene());
    let mut approver = SampleApprover::new(config.approver);
    let request = AiRunRequest {
        run_id: AiRunId(1),
        model: ModelConfig {
            provider_id: "ai_game_builder-stub".to_owned(),
            model: "scripted-stub-1".to_owned(),
            endpoint: String::new(),
            local_only: true,
        },
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: USER_REQUEST.to_owned(),
        }],
        tools: Vec::new(),
    };
    let mut events: Vec<AiEvent> = Vec::new();
    let outcome = runner
        .run_with_approver(
            &mut provider,
            &mut executor,
            request,
            &mut approver,
            &config.limits,
            &CancellationToken::new(),
            &mut |event| events.push(event),
        )
        .map_err(|error| format!("AI run failed: {error}; no scaffold written"))?;

    let (usage, outcome_label) = match outcome {
        RunnerOutcome::Completed { usage } => (usage, "Completed".to_owned()),
        RunnerOutcome::BudgetExhausted { reason } => {
            return Err(format!(
                "AI run stopped on budget ({reason}); no scaffold written"
            ));
        }
        RunnerOutcome::Cancelled => {
            return Err("AI run cancelled; no scaffold written".to_owned());
        }
    };

    let final_scene = executor.scene.clone();
    let (manifest_path, scene_path) = write_scaffold(&config.out_dir, &final_scene)?;

    Ok(BuilderReport {
        request: USER_REQUEST.to_owned(),
        outcome: outcome_label,
        usage,
        event_count: events.len(),
        executed_calls: executor.calls.clone(),
        approver_consulted: approver.consulted().to_vec(),
        applied_mutations: executor.applied_mutations,
        journal_revision: executor.journal.revision().0,
        provider_requests: provider.request_count(),
        final_scene,
        out_dir: config.out_dir.clone(),
        manifest_path,
        scene_path,
    })
}
