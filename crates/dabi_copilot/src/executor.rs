//! Internal scene/plan executor for the Copilot service.
//!
//! This module is deliberately crate-private: [`crate::Copilot`] owns
//! all persistent state (scene, journal, pending plans, counters) and
//! constructs one short-lived `CopilotExecutor` per
//! [`Copilot::ask`](crate::Copilot::ask) call. The executor maps tool
//! calls from the default catalog onto a [`CanonicalScene`] and a
//! [`CommandJournal`].
//!
//! # Supported tools and operation subset
//!
//! * `scene.plan` — validates the operation subset structurally and
//!   stages a plan against the current journal revision (no mutation).
//! * `transaction.preview` — validates the same operation subset and
//!   returns a prospective diff summary (no mutation).
//! * `transaction.apply` — commits a staged plan through the journal
//!   under [`Permission::Write`] as one atomic transaction.
//! * `transaction.undo` — undoes the most recent committed copilot
//!   transaction when its label matches.
//! * Every other catalog tool returns a structured error result
//!   (`ok: false`) and changes nothing.
//!
//! The supported operation shapes are `add_node`, `set_translation`,
//! and `set_scale` (see [`parse_operations`]). Every failure is
//! reported in-band as a [`ToolResult`] with `ok: false`,
//! `output: {"error": "..."}`, and `error: Some("...")`; the executor
//! never panics on malformed arguments and never returns `Err`.

use std::any::Any;
use std::collections::BTreeMap;

use dabi_ai_protocol::{ProtocolError, ToolCall, ToolExecutor, ToolResult, ToolSpec};
use dabi_asset_types::{CanonicalScene, NodeData};
use dabi_commands::{CommandContext, CommandJournal, DynCommand, Permission, Transaction, doc_mut};
use serde_json::{Map, Value, json};

/// Maximum number of operations accepted in one staged plan or
/// `transaction.preview` request (mirrors the `ai_game_builder`
/// sample bound of 16).
pub(crate) const MAX_OPERATIONS: usize = 16;

/// Prefix of the journal transaction label used by
/// `transaction.apply`: the full label is `copilot apply <plan_id>`.
pub(crate) const APPLY_LABEL_PREFIX: &str = "copilot apply ";

/// One parsed operation from the documented subset.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ParsedOp {
    /// Append a new node bound to an existing scene mesh.
    AddNode {
        /// Node name (non-empty; duplicates fail at apply time).
        name: String,
        /// Index into the scene's `meshes` resolved at parse time.
        mesh_index: usize,
        /// Translation in meters.
        translation: [f32; 3],
        /// Unit-quaternion rotation `(x, y, z, w)`.
        rotation_xyzw: [f32; 4],
        /// Per-axis scale.
        scale: [f32; 3],
    },
    /// Set the translation of the first node with a matching name.
    SetTranslation {
        /// Target node name.
        node_name: String,
        /// New translation in meters.
        translation: [f32; 3],
    },
    /// Set the scale of the first node with a matching name.
    SetScale {
        /// Target node name.
        node_name: String,
        /// New per-axis scale.
        scale: [f32; 3],
    },
}

impl ParsedOp {
    /// Short deterministic effect label used in preview diff
    /// summaries.
    fn effect_label(&self) -> String {
        match self {
            Self::AddNode { name, .. } => format!("add_node:{name}"),
            Self::SetTranslation { node_name, .. } => format!("set_translation:{node_name}"),
            Self::SetScale { node_name, .. } => format!("set_scale:{node_name}"),
        }
    }

    /// Whether this operation appends a node (increments node count).
    fn is_add_node(&self) -> bool {
        matches!(self, Self::AddNode { .. })
    }
}

/// A plan staged by `scene.plan` and awaiting `transaction.apply`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StoredPlan {
    /// Journal revision the plan was staged against.
    pub(crate) base_revision: u64,
    /// Parsed operations in application order.
    pub(crate) operations: Vec<ParsedOp>,
}

/// Pick a finite `f32` from a JSON number; overflow to infinity is
/// rejected by the finiteness check.
fn finite_f32(value: &Value) -> Option<f32> {
    let number = value.as_f64()?;
    // f64 -> f32 narrowing: overflow becomes +/-inf and is rejected
    // by the finiteness check below.
    #[allow(clippy::cast_possible_truncation)]
    let converted = number as f32;
    converted.is_finite().then_some(converted)
}

/// Parse a finite `[x, y, z]` JSON array.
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

/// Parse a finite `[x, y, z, w]` JSON array.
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

/// Reject object keys outside `allowed`, naming both `context` and
/// the first stray key in sorted key order.
fn reject_unknown_fields(
    obj: &Map<String, Value>,
    allowed: &[&str],
    context: &str,
) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{context}: unknown field {key:?}"));
        }
    }
    Ok(())
}

/// Resolve a `mesh` token for `add_node`: `"cube"` maps to the first
/// mesh named `StarterCube` (the starter-scene convention); any other
/// token maps to the first mesh whose name equals the token.
fn resolve_mesh(scene: &CanonicalScene, token: &str) -> Result<usize, String> {
    let wanted = if token == "cube" {
        "StarterCube"
    } else {
        token
    };
    scene
        .meshes
        .iter()
        .position(|mesh| mesh.name == wanted)
        .ok_or_else(|| {
            format!(
                "unknown mesh token {token:?}: scene has no mesh named {wanted:?} \
                 (use \"cube\" for the StarterCube mesh or an existing mesh name)"
            )
        })
}

/// Parse one operation object from the documented subset.
fn parse_operation(index: usize, item: &Value, scene: &CanonicalScene) -> Result<ParsedOp, String> {
    let context = format!("operation {index}");
    let obj = item
        .as_object()
        .ok_or_else(|| format!("{context}: must be an object"))?;
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{context}: needs a string \"op\""))?;
    match op {
        "add_node" => parse_add_node(&context, obj, scene),
        "set_translation" => parse_set_translation(&context, obj),
        "set_scale" => parse_set_scale(&context, obj),
        other => Err(format!(
            "{context}: unsupported op {other:?} \
             (supported ops: add_node, set_translation, set_scale)"
        )),
    }
}

/// Parse an `add_node` operation object.
fn parse_add_node(
    context: &str,
    obj: &Map<String, Value>,
    scene: &CanonicalScene,
) -> Result<ParsedOp, String> {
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
        context,
    )?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| format!("{context}: add_node needs a non-empty \"name\""))?;
    let mesh_token = match obj.get("mesh") {
        None => "cube",
        Some(Value::String(token)) if !token.is_empty() => token.as_str(),
        Some(_) => {
            return Err(format!(
                "{context}: add_node \"mesh\" must be a non-empty string"
            ));
        }
    };
    let mesh_index =
        resolve_mesh(scene, mesh_token).map_err(|message| format!("{context}: {message}"))?;
    let translation = obj
        .get("translation")
        .and_then(vec3_from_json)
        .ok_or_else(|| format!("{context}: add_node needs a finite \"translation\" [x, y, z]"))?;
    let scale = match obj.get("scale") {
        None => [1.0, 1.0, 1.0],
        Some(raw) => vec3_from_json(raw)
            .ok_or_else(|| format!("{context}: add_node \"scale\" must be finite [x, y, z]"))?,
    };
    let rotation_xyzw = match obj.get("rotation_xyzw") {
        None => [0.0, 0.0, 0.0, 1.0],
        Some(raw) => vec4_from_json(raw).ok_or_else(|| {
            format!("{context}: add_node \"rotation_xyzw\" must be finite [x, y, z, w]")
        })?,
    };
    Ok(ParsedOp::AddNode {
        name: name.to_owned(),
        mesh_index,
        translation,
        rotation_xyzw,
        scale,
    })
}

/// Parse a `set_translation` operation object.
fn parse_set_translation(context: &str, obj: &Map<String, Value>) -> Result<ParsedOp, String> {
    reject_unknown_fields(obj, &["op", "node", "translation"], context)?;
    let node_name = obj
        .get("node")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| format!("{context}: set_translation needs a non-empty \"node\""))?;
    let translation = obj
        .get("translation")
        .and_then(vec3_from_json)
        .ok_or_else(|| {
            format!("{context}: set_translation needs a finite \"translation\" [x, y, z]")
        })?;
    Ok(ParsedOp::SetTranslation {
        node_name: node_name.to_owned(),
        translation,
    })
}

/// Parse a `set_scale` operation object.
fn parse_set_scale(context: &str, obj: &Map<String, Value>) -> Result<ParsedOp, String> {
    reject_unknown_fields(obj, &["op", "node", "scale"], context)?;
    let node_name = obj
        .get("node")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| format!("{context}: set_scale needs a non-empty \"node\""))?;
    let scale = obj
        .get("scale")
        .and_then(vec3_from_json)
        .ok_or_else(|| format!("{context}: set_scale needs a finite \"scale\" [x, y, z]"))?;
    Ok(ParsedOp::SetScale {
        node_name: node_name.to_owned(),
        scale,
    })
}

/// Validate `value` (the `operations` argument) against the
/// documented subset and parse it. Checks are structural: node
/// existence for `set_translation`/`set_scale` and duplicate-name
/// rejection for `add_node` happen when the journal applies the
/// command, so those failures exercise real transaction atomicity.
pub(crate) fn parse_operations(
    value: &Value,
    scene: &CanonicalScene,
) -> Result<Vec<ParsedOp>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| "operations must be an array".to_owned())?;
    if items.is_empty() {
        return Err("operations must not be empty".to_owned());
    }
    if items.len() > MAX_OPERATIONS {
        return Err(format!(
            "operations has {} entries, exceeding the limit of {MAX_OPERATIONS}",
            items.len()
        ));
    }
    let mut parsed = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        parsed.push(parse_operation(index, item, scene)?);
    }
    Ok(parsed)
}

/// `add_node` as a `dabi_commands` command: appends the node on
/// apply, removes it by recorded index (name-checked) on revert.
struct AddNodeCommand {
    command_name: String,
    node: NodeData,
    applied_index: Option<usize>,
}

impl DynCommand for AddNodeCommand {
    fn name(&self) -> &str {
        &self.command_name
    }

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        if scene.nodes.iter().any(|node| node.name == self.node.name) {
            return Err(format!("duplicate node name {:?}", self.node.name));
        }
        let index = scene.nodes.len();
        scene.nodes.push(self.node.clone());
        self.applied_index = Some(index);
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn Any, _ctx: &CommandContext) -> Result<(), String> {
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

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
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

    fn revert(&mut self, doc: &mut dyn Any, _ctx: &CommandContext) -> Result<(), String> {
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

/// `set_scale` as a `dabi_commands` command: records the old scale on
/// apply so revert restores it exactly.
struct SetScaleCommand {
    command_name: String,
    node_name: String,
    scale: [f32; 3],
    old_scale: Option<[f32; 3]>,
}

impl DynCommand for SetScaleCommand {
    fn name(&self) -> &str {
        &self.command_name
    }

    fn apply(&mut self, doc: &mut dyn Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        let node = scene
            .nodes
            .iter_mut()
            .find(|node| node.name == self.node_name)
            .ok_or_else(|| format!("no node named {:?}", self.node_name))?;
        self.old_scale = Some(node.scale);
        node.scale = self.scale;
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn Any, _ctx: &CommandContext) -> Result<(), String> {
        let old = self
            .old_scale
            .ok_or_else(|| "set_scale command was never applied".to_owned())?;
        let scene = doc_mut::<CanonicalScene>(doc)?;
        let node = scene
            .nodes
            .iter_mut()
            .find(|node| node.name == self.node_name)
            .ok_or_else(|| format!("no node named {:?}", self.node_name))?;
        node.scale = old;
        self.old_scale = None;
        Ok(())
    }
}

/// Build the boxed command for one parsed operation.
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
        ParsedOp::SetScale { node_name, scale } => Box::new(SetScaleCommand {
            command_name: format!("scene.set_scale:{node_name}"),
            node_name: node_name.clone(),
            scale: *scale,
            old_scale: None,
        }),
    }
}

/// Successful structured tool result.
fn ok_result(call: &ToolCall, output: Value) -> ToolResult {
    ToolResult {
        call_id: call.id.clone(),
        ok: true,
        output,
        error: None,
    }
}

/// Structured in-band tool failure.
fn error_result(call: &ToolCall, message: impl Into<String>) -> ToolResult {
    let message = message.into();
    ToolResult {
        call_id: call.id.clone(),
        ok: false,
        output: json!({"error": message.clone()}),
        error: Some(message),
    }
}

/// Transaction label for a plan commit: `copilot apply <plan_id>`.
pub(crate) fn apply_label(plan_id: &str) -> String {
    format!("{APPLY_LABEL_PREFIX}{plan_id}")
}

/// Short-lived executor over borrowed [`crate::Copilot`] state. Built
/// once per ask, dropped before the reply is assembled.
pub(crate) struct CopilotExecutor<'a> {
    scene: &'a mut CanonicalScene,
    journal: &'a mut CommandJournal,
    pending_plans: &'a mut BTreeMap<String, StoredPlan>,
    next_plan_number: &'a mut u64,
    applied_labels: &'a mut Vec<String>,
    applied_ops: u32,
}

impl<'a> CopilotExecutor<'a> {
    /// Borrow the copilot-owned state for one ask.
    pub(crate) fn new(
        scene: &'a mut CanonicalScene,
        journal: &'a mut CommandJournal,
        pending_plans: &'a mut BTreeMap<String, StoredPlan>,
        next_plan_number: &'a mut u64,
        applied_labels: &'a mut Vec<String>,
    ) -> Self {
        Self {
            scene,
            journal,
            pending_plans,
            next_plan_number,
            applied_labels,
            applied_ops: 0,
        }
    }

    /// Number of scene operations committed by successful
    /// `transaction.apply` calls during this executor's lifetime.
    pub(crate) const fn applied_ops(&self) -> u32 {
        self.applied_ops
    }

    /// Handle `scene.plan`: validate and stage operations.
    fn scene_plan(&mut self, call: &ToolCall) -> ToolResult {
        let Some(obj) = call.arguments.as_object() else {
            return error_result(call, "scene.plan arguments must be a JSON object");
        };
        if let Err(message) =
            reject_unknown_fields(obj, &["operations", "description"], "scene.plan")
        {
            return error_result(call, message);
        }
        if let Some(description) = obj.get("description")
            && !description.is_string()
        {
            return error_result(call, "scene.plan: \"description\" must be a string");
        }
        let Some(raw_operations) = obj.get("operations") else {
            return error_result(call, "scene.plan needs an \"operations\" array");
        };
        let operations = match parse_operations(raw_operations, self.scene) {
            Ok(operations) => operations,
            Err(message) => return error_result(call, message),
        };
        let plan_id = format!("plan-{}", *self.next_plan_number);
        *self.next_plan_number = (*self.next_plan_number).saturating_add(1);
        let base_revision = self.journal.revision().0;
        self.pending_plans.insert(
            plan_id.clone(),
            StoredPlan {
                base_revision,
                operations,
            },
        );
        ok_result(
            call,
            json!({"plan_id": plan_id, "base_revision": base_revision}),
        )
    }

    /// Handle `transaction.preview`: structural validation and a
    /// prospective summary without mutation.
    fn transaction_preview(&mut self, call: &ToolCall) -> ToolResult {
        let Some(obj) = call.arguments.as_object() else {
            return error_result(call, "transaction.preview arguments must be a JSON object");
        };
        if let Err(message) = reject_unknown_fields(obj, &["operations"], "transaction.preview") {
            return error_result(call, message);
        }
        let Some(raw_operations) = obj.get("operations") else {
            return error_result(call, "transaction.preview needs an \"operations\" array");
        };
        let operations = match parse_operations(raw_operations, self.scene) {
            Ok(operations) => operations,
            Err(message) => return error_result(call, message),
        };
        let effects: Vec<String> = operations.iter().map(ParsedOp::effect_label).collect();
        let added_nodes = operations.iter().filter(|op| op.is_add_node()).count();
        let nodes_before = self.scene.nodes.len();
        let nodes_after = nodes_before.saturating_add(added_nodes);
        ok_result(
            call,
            json!({
                "diff": {
                    "operations": operations.len(),
                    "effects": effects,
                    "node_count_before": nodes_before,
                    "node_count_after": nodes_after,
                },
                "base_revision": self.journal.revision().0,
            }),
        )
    }

    /// Handle `transaction.apply`: commit a staged plan atomically
    /// through the journal.
    fn transaction_apply(&mut self, call: &ToolCall) -> ToolResult {
        let Some(obj) = call.arguments.as_object() else {
            return error_result(call, "transaction.apply arguments must be a JSON object");
        };
        if let Err(message) =
            reject_unknown_fields(obj, &["plan_id", "base_revision"], "transaction.apply")
        {
            return error_result(call, message);
        }
        let Some(plan_id) = obj.get("plan_id").and_then(Value::as_str) else {
            return error_result(call, "transaction.apply needs a string \"plan_id\"");
        };
        let Some(base_revision) = obj.get("base_revision").and_then(Value::as_u64) else {
            return error_result(
                call,
                "transaction.apply needs a non-negative integer \"base_revision\"",
            );
        };
        let Some(plan) = self.pending_plans.get(plan_id).cloned() else {
            return error_result(
                call,
                format!("unknown plan_id {plan_id:?}: no staged plan with that id"),
            );
        };
        if base_revision != plan.base_revision {
            return error_result(
                call,
                format!(
                    "stale base_revision {base_revision}: plan {plan_id:?} was staged against revision {}",
                    plan.base_revision
                ),
            );
        }
        let current_revision = self.journal.revision().0;
        if base_revision != current_revision {
            return error_result(
                call,
                format!(
                    "stale plan {plan_id:?}: base_revision {base_revision} != journal revision {current_revision}"
                ),
            );
        }
        let label = apply_label(plan_id);
        let mut txn = Transaction::new(label.clone(), self.journal.revision());
        for op in &plan.operations {
            txn = txn.push(command_box(op));
        }
        let doc: &mut dyn Any = self.scene;
        match self.journal.execute(doc, txn, Permission::Write) {
            Ok(receipt) => {
                self.pending_plans.remove(plan_id);
                self.applied_labels.push(label);
                let applied = u32::try_from(receipt.applied).unwrap_or(u32::MAX);
                self.applied_ops = self.applied_ops.saturating_add(applied);
                ok_result(call, json!({"revision": receipt.revision_after.0}))
            }
            Err(error) => error_result(call, format!("journal apply failed: {error}")),
        }
    }

    /// Handle `transaction.undo`: undo the newest committed
    /// transaction when its label matches the argument.
    fn transaction_undo(&mut self, call: &ToolCall) -> ToolResult {
        let Some(obj) = call.arguments.as_object() else {
            return error_result(call, "transaction.undo arguments must be a JSON object");
        };
        if let Err(message) = reject_unknown_fields(obj, &["label"], "transaction.undo") {
            return error_result(call, message);
        }
        let Some(label) = obj.get("label").and_then(Value::as_str) else {
            return error_result(call, "transaction.undo needs a string \"label\"");
        };
        match self.applied_labels.last() {
            None => {
                return error_result(call, "nothing to undo: no committed copilot transaction");
            }
            Some(last) if last != label => {
                return error_result(
                    call,
                    format!(
                        "no committed transaction with label {label:?} at the top of the undo stack (top label is {last:?})"
                    ),
                );
            }
            Some(_) => {}
        }
        let doc: &mut dyn Any = self.scene;
        match self.journal.undo(doc) {
            Ok(Some(receipt)) => {
                self.applied_labels.pop();
                ok_result(call, json!({"revision": receipt.revision_after.0}))
            }
            Ok(None) => error_result(call, "nothing to undo"),
            Err(error) => error_result(call, format!("journal undo failed: {error}")),
        }
    }
}

impl ToolExecutor for CopilotExecutor<'_> {
    fn execute(&mut self, call: &ToolCall, _spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        let result = match call.tool.as_str() {
            "scene.plan" => self.scene_plan(call),
            "transaction.preview" => self.transaction_preview(call),
            "transaction.apply" => self.transaction_apply(call),
            "transaction.undo" => self.transaction_undo(call),
            other => error_result(
                call,
                format!("tool not available in copilot service: {other}"),
            ),
        };
        Ok(result)
    }
}
