# ai_game_builder — deterministic headless AI-runner scene builder

Headless slice for the `dabi_ai_protocol` multi-turn host loop: an
AI-style request ("build a tiny shooter arena scene: ground cube
and two target cubes") is driven through the real `AiRunner`, the
default tool catalog, an approver, and a recording executor that
applies the approved plan through a real `dabi_commands` journal;
the resulting scene is scaffolded as a Dabi project on disk. No
window, no rendering, no network, no LLM.

## Run

```sh
cargo run -q -p ai_game_builder -- <out-dir>
cargo run -q -p ai_game_builder -- --out <out-dir>
cargo test -p ai_game_builder
```

Expected output (measured on this host, out dir
`/tmp/opencode/ai-builder-demo/arena_project`):

```text
request=build a tiny shooter arena scene: ground cube and two target cubes
outcome=Completed tool_calls_executed=2 applied_mutations=4 journal_revision=1 events=8 provider_requests=3
final_scene name=main nodes=4 meshes=1 materials=0
out_dir=/tmp/opencode/ai-builder-demo/arena_project manifest=/tmp/opencode/ai-builder-demo/arena_project/arena_project.dabiproject scene=/tmp/opencode/ai-builder-demo/arena_project/scenes/main.dabiscene
AI_BUILDER_OK
```

The out dir must be missing or empty (mirroring `dabi new`);
re-running into a non-empty dir fails and leaves it untouched.
Exit code is 0 iff the run completed, mutations were applied, and
the written scaffold reloaded validly; 1 with
`AI_BUILDER_FAIL` on stderr on failure; 2 on a usage error
(missing/extra arguments; `-h` prints usage).

Written files:

```text
<out>/<name>.dabiproject   canonical dabi_scene_types::ProjectManifest (pretty JSON)
<out>/scenes/main.dabiscene  dabi_scene::save_scene_file envelope (format_version 1)
```

## What it demonstrates

- The real `dabi_ai_protocol::AiRunner` multi-turn loop
  (`run_with_approver`) over the real `default_catalog()` — 21
  tools, of which this flow uses two: `scene.plan`
  (`StageOnly`, arguments `{operations, description?}`) stages a
  plan, then `transaction.apply` (`LocalMutation`, arguments
  `{plan_id, base_revision}`) commits it. A third, empty provider
  round completes the run. Budgets are small
  (`RunnerLimits { max_iterations: 6, max_tool_calls: 8 }`).
- Approvals via `ProposalApprover`: the in-sample approver
  approves every risk up to and including `LocalMutation` (the
  task-scoped mutation-consent analogue) and rejects higher.
  (`AiRunner::run`'s policy approver can never auto-approve
  mutations — `ToolProposal::auto_approve` returns `false` above
  `StageOnly` — so the mutation tier needs the explicit-approver
  entry point, which is exactly the seam the editor bridge uses.)
- A recording `ToolExecutor` that really executes: `scene.plan`
  validates and stages the operation subset below against the
  journal revision; `transaction.apply` checks the staged
  `plan_id`/`base_revision`, builds `dabi_commands` commands
  (`DynCommand` impls for the two ops), and commits them through
  `CommandJournal::execute` under `Permission::Write` against the
  in-memory scene — the faithful headless analogue of the editor
  bridge applying an approved transaction to the live scene.
  `transaction.preview` validates/counts without mutating and
  `transaction.undo` undoes through the journal; every other tool
  is reported unsupported by the executor, not faked.
- Manual scaffolding mirroring `dabi new`'s layout without a
  `dabi_cli` dependency (samples are Tier 6, like the CLI):
  manifest serialized from the canonical `ProjectManifest`
  struct, scene written via `dabi_scene::save_scene_file`, then
  both reloaded (`load_project_manifest` + `load_scene`) and
  compared before `AI_BUILDER_OK` prints.

## Stub provider honesty (read this)

There is **no network and no LLM** in this sample. The provider
is an in-sample scripted stub (`ScriptedStubProvider`, mirroring
the explicitly-labeled `StubProvider` test double in
`crates/dabi_ai_protocol/tests/runner_loop.rs`): it replays a
fixed queue of rounds, records every request, and reports fixed
usage (24 prompt / 9 completion tokens per round, no cost). The
`provider-ureq` feature of `dabi_ai_protocol` — the real
OpenAI-compatible client — is deliberately **not** enabled by
this sample, so builds stay offline and deterministic. A real
host swaps the stub for `OpenAiCompatibleProvider` and the sample
approver for an interactive bridge; the runner, catalog,
executor, and journal path do not change.

## Mutation subset (explicit limits)

`scene.plan`'s `operations` accepts at most 16 entries of exactly
two shapes; anything else (unknown op/field, wrong shape,
non-finite numbers, duplicate node names) is rejected at staging:

- `{"op": "add_node", "name": ..., "mesh": "cube",
  "translation": [x,y,z], "scale": [x,y,z]?,
  "rotation_xyzw": [x,y,z,w]?}` — appends a node bound to the
  starter cube mesh (the `"cube"` token resolves to the mesh
  named `StarterCube`). Defaults: scale `[1,1,1]`, identity
  rotation.
- `{"op": "set_translation", "node": ..., "translation": [x,y,z]}` —
  sets the first matching node's translation.

The scripted arena is: add `Ground` (cube scaled `[12, 0.5, 12]`
at `[0, -0.25, 0]`), add `TargetA`/`TargetB` (`[±2, 1, -3]`,
scale `0.5`), and set `StarterCube`'s translation to `[0, 1, 0]`
— 4 journal commands in 1 transaction (revision 0 → 1), final
scene 4 nodes / 1 shared mesh.

## Atomicity and failure modes

The scaffold is written only after the runner reports
`Completed`. Budget exhaustion, cancellation, provider/runner
errors (malformed turn, unknown tool), and a non-empty target
return `Err` before anything is created. A completed run whose
approvals rejected the mutations is still `Ok` at the library
level (`applied_mutations == 0`, starter scene written); the
binary maps that case to `AI_BUILDER_FAIL` / exit 1.

## Tests (`tests/builder.rs`, 8 tests)

- Happy path: 4 mutations applied, journal revision 1, approver
  consulted for `scene.plan` (StageOnly) then
  `transaction.apply` (LocalMutation), scaffold reloads equal.
- Stub script flow: executor received exactly the two calls with
  the documented subset arguments (`plan-1`, `base_revision 0`,
  op sequence `add_node×3, set_translation`).
- Determinism: two runs into same-named dirs produce
  byte-identical manifest and scene files.
- Reject path: reject-all approver → executor never called,
  `applied_mutations == 0`, written scene == starter scene.
- Budget exhaustion (`max_iterations: 1`): `Err` naming the
  iterations gate; no manifest/scene written.
- Malformed provider turn: transport `Err`, no panic, no files.
- Unknown-tool proposal: catalog validation `Err`, no files.
- Non-empty target: refused before the run, sentinel untouched.

## Limitations (honest)

Headless data only: no rendering, no editor, no live scene —
mutations land in an in-memory `CanonicalScene` via the commands
journal and are persisted once at the end. The provider is a
scripted stub (see above); the operation subset is deliberately
tiny. The starter cube builder is mirrored in-sample from
`dabi_cli::starter_scene` (reference read, no dependency), and
the `CommandRegistry` factory API is not used — parameterized
commands are constructed directly and pushed into the
transaction, because registry factories are zero-argument.
