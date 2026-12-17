# Research — skill host probe: VFS-contained skill discovery into the AI skill registry (`dabi_skill_host`)

Date: **2026-12-17**. Host: Linux x86_64, `rustc 1.100.1
(20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,
workspace toolchain channel `stable` (`rust-toolchain.toml`).

Scope: Tier-5 `dabi_skill_host` service crate (coverage row 82 Tier-5
services and the skill-host half of row 72, spec §10.3). It adds the
filesystem-facing loader around the existing
`dabi_ai_protocol::skills` registry: discover `skill.json` manifests
under a project mount through `dabi_vfs` containment, validate them
against the AI tool catalog through `SkillRegistry::register`, and
expose the loaded registry / `SkillConfig` for an `AiRunner`. It changes
no other crate's code, adds no third-party dependencies, and performs no
network access.

**Verdict: VERIFIED (scoped).** `cargo test -p dabi_skill_host --locked`
passes **16 integration tests** in `tests/skill_host.rs` plus **1
crate-doc doctest** (0 unit tests); `cargo clippy -p dabi_skill_host
--all-targets --locked -- -D warnings` is clean;
`RUSTDOCFLAGS="-D warnings" cargo doc -p dabi_skill_host --no-deps
--locked` is clean; `cargo fmt -p dabi_skill_host -- --check` is clean.

## 1. Dependencies and graph

- Direct dependencies: `dabi_ai_protocol` (path, Tier 2b), `dabi_vfs`
  (path, Tier 1), `serde` / `serde_json` / `thiserror` (existing
  workspace pins 1.0.230 / 1.0.157 / 2.0.21). No editor, CLI, network,
  or runtime dependencies; no new external crates.
- `cargo tree -p dabi_skill_host --locked -e normal --prefix none`
  contains **17 unique packages**: 4 workspace crates (`dabi_skill_host`,
  `dabi_ai_protocol`, `dabi_commands`, `dabi_vfs`) and 13 external
  crates already present for the protocol crate's serde/serde_json/
  thiserror stack (`serde`, `serde_core`, `serde_derive`, `serde_json`,
  `itoa`, `memchr`, `zmij`, `thiserror`, `thiserror-impl`, `proc-macro2`,
  `quote`, `syn`, `unicode-ident`).
- `Cargo.lock` contribution of this slice: one `[[package]]` block
  `dabi_skill_host` 0.1.0 with the five direct dependencies (11 added
  lines). Root `Cargo.toml` gains one member line
  `"crates/dabi_skill_host",` after `crates/dabi_plugin`. (Concurrent
  parallel slices also touch the workspace manifest/lock; the overall
  diff is larger than this crate's contribution.)
- Layering: Tier 5 consuming only Tiers 1 and 2b. The parallel `xtask`
  slice already lists `("dabi_skill_host", TIER_5)` in `TIER_TABLE`.

## 2. Public API (`crates/dabi_skill_host/src/lib.rs`)

```rust
pub const MANIFEST_FILE_NAME: &str = "skill.json";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillIssue { pub path: String, pub message: String }
impl Display for SkillIssue; // "path: message"

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillSource {
    pub dir: String,
    pub manifest_path: VfsPath,
    pub prompt_file: Option<VfsPath>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SkillHostError {
    Root { root: String, source: VfsError },
    Vfs { path: String, source: VfsError },
    InvalidSkills(Vec<SkillIssue>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillHost { /* registry: SkillRegistry, sources: BTreeMap<String, SkillSource> */ }

impl SkillHost {
    pub fn load(root: impl AsRef<Path>, catalog: &ToolCatalog) -> Result<Self, SkillHostError>;
    pub fn from_vfs(vfs: &dyn Vfs, catalog: &ToolCatalog) -> Result<Self, SkillHostError>;
    pub fn registry(&self) -> &SkillRegistry;
    pub fn manifest(&self, name: &str) -> Option<&SkillManifest>;
    pub fn names(&self) -> Vec<String>;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn source(&self, name: &str) -> Option<&SkillSource>;
    pub fn skill_config(&self, active: &[&str]) -> SkillConfig;
}
```

- `SkillHost::load` mounts the host directory as `FsVfs` (canonicalized
  root, symlink-rejecting resolution) and calls `from_vfs`; a mount
  failure is `SkillHostError::Root`. `from_vfs` accepts any `&dyn Vfs`
  with the skills root at the virtual root, which is what makes
  `MemVfs` tests exercise the same discovery/validation path.
- `SkillHost` derives `Clone, Debug, PartialEq, Eq`, so repeated loads
  are directly comparable in tests. `registry`/`manifest`/`names`/
  `len`/`is_empty`/`source` are read-only accessors; `names()` is the
  registry's sorted key order (independent of directory order).
- `skill_config` clones the registry into an `Arc` and calls
  `SkillConfig::new` with the requested names in order. It is infallible
  and does **not** validate active names: like direct `SkillConfig`
  construction, an unknown name fails at run start with
  `ProtocolError::UnknownSkill` and duplicate names activate once (first
  occurrence wins), as `dabi_ai_protocol` documents.

## 3. Directory layout and discovery rules (v1)

```text
<root>/
  scene-planner/
    skill.json          manifest (required for the directory to count)
    PROMPT.md           optional prompt body referenced by skill.json
  other-skill/
    skill.json
```

Rules implemented by `from_vfs` (deterministic across backends):

1. Root entries come from `Vfs::list_dir(VfsPath::root())`; a root-level
   listing failure is `SkillHostError::Vfs { path: "", source }` (the
   only use of that variant). Candidate directories are sorted by name.
2. Regular files at the root are ignored (including a root-level
   `skill.json`, which is not a skill directory).
3. Only top-level directories are scanned. Names starting with `.`
   (including `.git`) and the name `target` are skipped entirely,
   whatever they contain.
4. A directory with no `skill.json` (`read_to_string` returns
   `VfsError::NotFound`) is ignored: docs/assets/prompt-only folders do
   not fail a load. Deeper nested directories are never scanned.
5. Anything present at `<dir>/skill.json` that cannot be read as UTF-8
   text — a directory (`IsADirectory`), invalid UTF-8, an I/O error, or a
   symlink rejected by `FsVfs` — becomes a per-skill issue at
   `<dir>/skill.json`.
6. Directories are processed in sorted directory-name order, so
   duplicate-name detection and issue ordering are stable.
7. Zero discovered skills is valid: an empty host (`is_empty() == true`)
   is returned. No error is raised for an empty root.

## 4. Manifest format (`skill.json`)

Strict JSON object parsed with `#[serde(deny_unknown_fields)]`; all of
`name`, `description`, `tools`, `version` are required, and exactly one
of inline `system_prompt` or `system_prompt_file` must be present (JSON
`null` is treated as absent):

```json
{
  "name": "scene-planner",
  "description": "Plans scene edits after inspecting the current scene.",
  "system_prompt": "Inspect the scene before proposing any changes.",
  "tools": ["scene.inspect", "scene.plan"],
  "version": "1.0.0"
}
```

Prompt file alternative (resolved relative to the skill's own
directory):

```json
{
  "name": "file-prompted",
  "description": "Reads its prompt from a sibling file.",
  "system_prompt_file": "PROMPT.md",
  "tools": ["project.search", "project.describe"],
  "version": "1.0.0"
}
```

- Unknown fields (e.g. `systemPrompt`, `allowed_tools`, `extra`) are
  rejected rather than silently ignored, catching manifest typos.
  Missing `name`/`description`/`tools`/`version` reports serde's
  `missing field \`...\`` error.
- `system_prompt_file` is parsed with `VfsPath::parse` and joined as
  `<skill_dir>/<normalized value>`. Absolute paths, `..` traversal,
  backslashes, drive prefixes, and NUL bytes are rejected by the path
  parser; the empty path/`.` is rejected explicitly (it names a
  directory). The body is read with `Vfs::read_to_string`. Both prompt
  fields set or neither set is an issue.
- `SkillSource` records the skill directory name, manifest virtual path,
  and the resolved prompt-file virtual path when the file form was used.
- `tools: []` is valid and preserves the protocol's unrestricted-tool
  semantics; every listed tool must exist in the catalog passed to the
  loader.

## 5. Validation and error model

Per skill, first failure in this order yields exactly one `SkillIssue`
with `path == "<dir>/skill.json"` (a malformed directory name from a
custom `Vfs` is reported at the directory name) and a human-readable
`message`:

1. manifest read (missing -> directory ignored, other VFS error ->
   `cannot read manifest: ...`);
2. strict JSON parse (`invalid JSON: ...`);
3. prompt selection/containment/VFS read (`system_prompt_file ...`);
4. `SkillRegistry::register(manifest, catalog)` — the protocol crate
   remains the validation authority: empty/whitespace name, empty/
   whitespace system prompt (including a blank prompt file), duplicate
   name, then first unknown tool in manifest order.

Valid skills are registered into a scratch registry as the sorted scan
proceeds, so a duplicate name is reported for the later sorted
directory. All directories are still checked after an issue (collect-all
across skills); afterwards, if any issues exist, they are sorted by
`(path, message)` and returned as `SkillHostError::InvalidSkills` with
no host. The error's `Display` renders the count followed by each
`path: message` in that order.

`SkillHostError` is `#[derive(Debug, Error, PartialEq, Eq)]`, so callers
and tests can match variants or compare complete errors. `SkillIssue`
has `path` and `message` fields only; messages are diagnostic text, not
a stable machine enum.

## 6. Tests and measured load results

`crates/dabi_skill_host/tests/skill_host.rs` (16 tests when built on
Linux; 13 `MemVfs`-backed, 3 real-directory `FsVfs` with a self-cleaning
`TempRoot`, one of those `#[cfg(unix)]`):

| Area | Tests / observed result |
|---|---|
| Happy path `MemVfs` | 2 valid skills written in reverse directory order load sorted by skill name; manifests preserved exactly (prompt/description/tools/version); `SkillSource` paths tracked; empty `tools` valid |
| Catalog validation | unknown tool reported once at manifest path naming skill and first unknown tool only; `tools: []` accepted |
| Strict manifest parsing | malformed JSON; missing `name`/`description`/`tools`/`version`; missing prompt source; unknown extra fields `extra`/`systemPrompt`/`allowed_tools` all rejected as issues |
| Registry rules | empty/whitespace name; empty/whitespace inline prompt; duplicate name across dirs reported at later sorted dir |
| Aggregation & determinism | 3 invalid skills collected in one `InvalidSkills` sorted by path; rendered order checked; repeated successful loads compare equal; repeated failing loads produce equal errors |
| Discovery ignores | empty root -> valid empty host; root files (incl. root `skill.json`), hidden dirs `.hidden`/`.git`, `target`, manifest-less dirs, deeper nested `skill.json` all ignored; one real skill still loads |
| Prompt files | `PROMPT.md` and `prompts/main.md` read through VFS, exact content, paths in `SkillSource`; both/neither; missing file; `../outside.md`, `/etc/passwd`, `prompts/../../outside.md`, `a\b.md`, `""`, `.` all rejected without reading target; blank file rejected by registry; directory prompt path rejected |
| `SkillConfig` | activation order and duplicates preserved in `active`; registry snapshot shared via `Arc` (pointer equality on cloned handle); `resolve_active` returns activation order deduped; unknown active name yields `ProtocolError::UnknownSkill`; empty active valid |
| Real `FsVfs` | temp directory with 2 valid skills (inline + file prompt), root file, manifest-less dir, hidden dir, `target` dir -> loads 2 sorted; adding one unknown-tool skill reports one issue at `broken/skill.json`; missing/file root -> `SkillHostError::Root` with `VfsError::InvalidRoot` |
| `FsVfs` symlinks (unix) | symlinked skill directory is skipped by `list_dir` (not loaded); symlinked `PROMPT.md` fails as an issue mentioning symlink and never leaks target content |

Doctest in the crate docs builds a `MemVfs` skill and checks
`names()`, inline prompt lookup, and `skill_config` active list.

Measured runs of `cargo test -p dabi_skill_host --locked`: integration
binary 16 passed / 0 failed (0.01 s reported for the test run), doctests
1 passed / 0 failed. `cargo clippy -p dabi_skill_host --all-targets
--locked -- -D warnings` and rustdoc with `-D warnings` pass. No
build-time or performance numbers are claimed beyond these command
results because the workspace was shared with concurrent agents holding
the cargo build locks.

## 7. Non-goals and follow-ups (honest limits)

- No marketplace, installation, download/update, or network access.
- No hot reload / filesystem watcher; each load is a one-shot snapshot.
- No editor/CLI UI wiring and no `skill.inspect` executor hookup in this
  slice: `host.registry()`/`host.manifest()` expose the data a future
  `skill.inspect` handler or editor panel can consume, and
  `AiRunner::with_skills(host.skill_config(&[...]))` is the integration
  path (runner-side activation semantics are unchanged).
- No multi-level skill layouts, multiple roots/overlays, archive
  packaging, manifest `version` negotiation (`version` stays opaque),
  skill code execution, or caching between loads.
- Symlink policy is inherited from `FsVfs` (never followed); `MemVfs`
  has no symlinks.
