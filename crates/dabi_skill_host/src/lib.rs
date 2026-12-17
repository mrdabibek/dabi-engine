//! Dabi Engine skill host service (Tier 5): discovers on-disk skill
//! manifests through `dabi_vfs` containment, validates them against the
//! AI tool catalog, and exposes the loaded registry/config for an
//! `AiRunner` (spec §10.3 host/loader slice).
//!
//! [`SkillRegistry::register`] in `dabi_ai_protocol` stays the single
//! validation authority for skill manifests. This crate adds only the
//! filesystem-facing layer around it: deterministic discovery under a
//! [`Vfs`] root, strict manifest-file parsing, and prompt-file loading
//! with virtual-path containment.
//!
//! # Directory layout (v1)
//!
//! [`SkillHost::load`] mounts a host directory as an [`FsVfs`] and
//! delegates to [`SkillHost::from_vfs`], which treats the virtual root
//! as the skills root. Only one directory level is scanned:
//!
//! ```text
//! <root>/
//!   scene-planner/
//!     skill.json          manifest (required for the directory to count)
//!     PROMPT.md           optional prompt body, referenced by skill.json
//!   another-skill/
//!     skill.json
//! ```
//!
//! Discovery rules (deterministic, v1):
//!
//! - The root is listed with [`Vfs::list_dir`] (sorted by name by the
//!   VFS contract; this crate sorts candidates again to be explicit).
//! - Regular files at the root are ignored (including a root-level
//!   `skill.json`, which is not a skill directory).
//! - Only top-level directories are considered. Directories whose name
//!   starts with `.` (so `.git` and other hidden directories) and
//!   directories named `target` are skipped entirely, whatever they
//!   contain.
//! - A top-level directory with no `skill.json` ([`VfsError::NotFound`])
//!   is ignored — folders for assets, docs, or future layout extensions
//!   do not fail the load. Deeper nested directories are never scanned.
//! - Anything that exists at `<dir>/skill.json` but cannot be read as
//!   UTF-8 text (a directory, invalid UTF-8, an I/O failure, or a
//!   symlink rejected by [`FsVfs`]) is reported as a per-skill issue.
//! - Directories are processed in sorted directory-name order, so
//!   duplicate-name detection and multi-error collection order are
//!   stable across loads and backends.
//!
//! Zero discovered skills is valid: the host is empty and
//! [`SkillHost::is_empty`] returns `true`.
//!
//! # Manifest file (`skill.json`)
//!
//! Each `skill.json` is a strict JSON object with `deny_unknown_fields`:
//! all of `name`, `description`, `system_prompt` (or
//! `system_prompt_file`), `tools`, and `version` must be present, and
//! any extra field (for example a typo such as `systemPrompt`) is an
//! error rather than silently ignored. Field meanings match
//! [`SkillManifest`] exactly:
//!
//! ```json
//! {
//!   "name": "scene-planner",
//!   "description": "Plans scene edits after inspecting the current scene.",
//!   "system_prompt": "Inspect the scene before proposing any changes.",
//!   "tools": ["scene.inspect", "scene.plan"],
//!   "version": "1.0.0"
//! }
//! ```
//!
//! `tools: []` is valid and means unrestricted (the registry/runner
//! semantics). Every listed tool must exist in the catalog passed to
//! [`SkillHost::load`]/[`SkillHost::from_vfs`].
//!
//! ## Prompt file alternative
//!
//! Instead of inline `system_prompt`, a manifest may specify exactly one
//! of `system_prompt` or `system_prompt_file`:
//!
//! ```json
//! {
//!   "name": "file-prompted",
//!   "description": "Reads its prompt from a sibling file.",
//!   "system_prompt_file": "PROMPT.md",
//!   "tools": [],
//!   "version": "1.0.0"
//! }
//! ```
//!
//! `system_prompt_file` is parsed as a normalized [`VfsPath`] and
//! resolved relative to the skill's own directory (`<dir>/<value>`), so
//! absolute paths, `..` traversal, backslashes, drive prefixes, and NUL
//! bytes are rejected by [`VfsPath::parse`]; the empty path (or `.`) is
//! rejected because it names the directory, not a file. The prompt is
//! read with [`Vfs::read_to_string`]. Setting both fields or neither is
//! an error. JSON `null` for either prompt field is treated as absent.
//! An empty or whitespace-only prompt body (inline or from file) is
//! rejected by the registry's own empty-system-prompt check.
//!
//! # Validation semantics (fail-fast per skill, collect-all across skills)
//!
//! Each directory is validated independently in sorted order:
//!
//! 1. read and parse `skill.json` (strict JSON, unknown fields rejected,
//!    all required fields present);
//! 2. resolve `system_prompt` / `system_prompt_file` (containment and
//!    VFS read as described above);
//! 3. register the assembled [`SkillManifest`] into a scratch
//!    [`SkillRegistry`] against the supplied catalog — first failure wins
//!    in [`SkillRegistry::register`]'s order: empty name, empty system
//!    prompt, duplicate name against earlier valid skills, first unknown
//!    tool in manifest order.
//!
//! A skill that fails any step contributes exactly one [`SkillIssue`]
//! (`path` is its manifest virtual path `<dir>/skill.json`; a malformed
//! directory name returned by a custom backend is reported at the
//! directory name; `message` says what failed). Other directories are
//! still checked, so
//! one load reports every invalid skill at once. If any issues exist,
//! `from_vfs` returns [`SkillHostError::InvalidSkills`] with issues
//! sorted by `(path, message)` and no host is returned. Only root-level
//! failures (mounting the root, listing it) use the other
//! [`SkillHostError`] variants.
//!
//! # Using the host with `AiRunner`
//!
//! [`SkillHost::registry`] exposes the loaded [`SkillRegistry`],
//! [`SkillHost::manifest`] looks up one manifest,
//! [`SkillHost::names`] lists skill names sorted, and
//! [`SkillHost::source`] reports where each skill came from.
//! [`SkillHost::skill_config`] clones the registry into an [`Arc`] and
//! builds a [`SkillConfig`] with the requested activation names in
//! order. Like [`SkillConfig::new`], it does not validate the active
//! names: an unknown name fails the run at activation time with
//! `ProtocolError::UnknownSkill`, and duplicate active names activate
//! once (first occurrence wins).
//!
//! # Errors
//!
//! All failures are typed in [`SkillHostError`]:
//!
//! - [`SkillHostError::Root`] — [`SkillHost::load`] could not mount the
//!   host directory as an [`FsVfs`] (missing path, not a directory).
//! - [`SkillHostError::Vfs`] — listing the VFS root failed. Per-skill
//!   read failures are [`SkillIssue`]s inside `InvalidSkills` instead,
//!   so they do not stop the scan of later directories.
//! - [`SkillHostError::InvalidSkills`] — one or more skill directories
//!   failed validation (sorted, one issue per invalid skill).
//!
//! # Non-goals (v1)
//!
//! No skill marketplace, discovery over the network, install/update/
//! uninstall, version negotiation (`version` is stored opaquely as in
//! [`SkillManifest`]), hot reload or filesystem watching, editor UI,
//! skill code execution, or multi-level directory layouts. This crate
//! reads files only through [`Vfs`]; it performs no direct host
//! filesystem I/O outside [`FsVfs`].
//!
//! # Example
//!
//! ```
//! use dabi_ai_protocol::default_catalog;
//! use dabi_skill_host::SkillHost;
//! use dabi_vfs::{MemVfs, Vfs, VfsPath};
//!
//! let vfs = MemVfs::new();
//! let manifest = r#"{
//!   "name": "scene-reviewer",
//!   "description": "Reviews scene edits before they are applied.",
//!   "system_prompt": "Inspect the scene before proposing edits.",
//!   "tools": ["scene.inspect", "scene.plan"],
//!   "version": "1.0.0"
//! }"#;
//! let path = VfsPath::parse("scene-reviewer/skill.json").expect("relative path");
//! vfs.write_atomic(&path, manifest.as_bytes()).expect("write fixture");
//!
//! let host = SkillHost::from_vfs(&vfs, &default_catalog()).expect("valid skill");
//! assert_eq!(host.names(), vec!["scene-reviewer".to_owned()]);
//! assert_eq!(
//!     host.manifest("scene-reviewer")
//!         .map(|manifest| manifest.system_prompt.as_str()),
//!     Some("Inspect the scene before proposing edits.")
//! );
//! let config = host.skill_config(&["scene-reviewer"]);
//! assert_eq!(config.active, vec!["scene-reviewer".to_owned()]);
//! ```

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use dabi_ai_protocol::{SkillConfig, SkillManifest, SkillRegistry, ToolCatalog};
use dabi_vfs::{EntryKind, FsVfs, Vfs, VfsError, VfsPath};
use serde::Deserialize;
use thiserror::Error;

/// File name of a skill manifest inside each skill directory.
pub const MANIFEST_FILE_NAME: &str = "skill.json";

/// Top-level directory names skipped during discovery (in addition to
/// hidden directories whose name starts with `.`).
const SKIPPED_DIRS: [&str; 1] = ["target"];

/// One invalid skill directory reported by [`SkillHost::from_vfs`].
///
/// Each invalid directory yields at most one issue (the first failure in
/// validation order). Issues are sorted by `path` (then `message`) inside
/// [`SkillHostError::InvalidSkills`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillIssue {
    /// Virtual path of the offending manifest (`<dir>/skill.json`).
    pub path: String,
    /// Human-readable reason the skill directory was rejected. Messages
    /// name the failing field/tool and are intended for logs and
    /// diagnostics, not machine parsing.
    pub message: String,
}

impl fmt::Display for SkillIssue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.path, self.message)
    }
}

/// Where a loaded skill came from inside the skills root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillSource {
    /// Top-level directory name under the skills root.
    pub dir: String,
    /// Virtual path of the parsed manifest (`<dir>/skill.json`).
    pub manifest_path: VfsPath,
    /// Virtual path of the prompt file read for `system_prompt_file`, if
    /// the manifest used the file form.
    pub prompt_file: Option<VfsPath>,
}

/// Everything that can go wrong loading a [`SkillHost`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SkillHostError {
    /// [`SkillHost::load`] could not mount the host directory as an
    /// [`FsVfs`] (missing path, unreadable path, or not a directory).
    #[error("cannot mount skill root {root:?}: {source}")]
    Root {
        /// Host path supplied by the caller, as displayed.
        root: String,
        /// Underlying VFS mount failure.
        #[source]
        source: VfsError,
    },
    /// A host-level virtual filesystem operation failed (listing the
    /// skill root). Per-skill read failures are reported as
    /// [`SkillIssue`] entries inside [`SkillHostError::InvalidSkills`]
    /// instead so one bad file does not hide later skills.
    #[error("skill host VFS error at {path:?}: {source}")]
    Vfs {
        /// Virtual path the operation targeted (`""` for the root).
        path: String,
        /// Underlying VFS failure.
        #[source]
        source: VfsError,
    },
    /// One or more discovered skill directories failed validation. The
    /// issues are sorted by `(path, message)`; no host is returned.
    #[error("{}", format_issues(.0))]
    InvalidSkills(Vec<SkillIssue>),
}

/// Renders [`SkillHostError::InvalidSkills`] as a single summary line.
fn format_issues(issues: &[SkillIssue]) -> String {
    let mut rendered = format!("{} invalid skill(s)", issues.len());
    for issue in issues {
        rendered.push_str("; ");
        rendered.push_str(&issue.path);
        rendered.push_str(": ");
        rendered.push_str(&issue.message);
    }
    rendered
}

/// Strict on-disk manifest shape (`skill.json`). `system_prompt` and
/// `system_prompt_file` are mutually exclusive alternatives; everything
/// else maps one-to-one to [`SkillManifest`]. Unknown fields are rejected.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillFile {
    name: String,
    description: String,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    system_prompt_file: Option<String>,
    tools: Vec<String>,
    version: String,
}

/// Skills loaded from one virtual filesystem root (see module docs).
///
/// Holds the validated [`SkillRegistry`] plus per-skill source metadata.
/// Cloning is cheap enough for host bookkeeping (the registry is a
/// `BTreeMap` of manifests); [`SkillHost::skill_config`] clones it into
/// an [`Arc`] for runner sharing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillHost {
    registry: SkillRegistry,
    sources: BTreeMap<String, SkillSource>,
}

impl SkillHost {
    /// Loads skills from a host directory.
    ///
    /// Mounts `root` as an [`FsVfs`] (canonicalizing it and enforcing the
    /// VFS symlink-containment policy) and delegates to
    /// [`SkillHost::from_vfs`]. A root that cannot be mounted fails with
    /// [`SkillHostError::Root`].
    pub fn load(root: impl AsRef<Path>, catalog: &ToolCatalog) -> Result<Self, SkillHostError> {
        let root = root.as_ref();
        let vfs = FsVfs::new(root).map_err(|source| SkillHostError::Root {
            root: root.display().to_string(),
            source,
        })?;
        Self::from_vfs(&vfs, catalog)
    }

    /// Loads skills from the root of `vfs` (see the module docs for the
    /// discovery and validation rules).
    ///
    /// Lists the root, scans sorted top-level non-hidden/non-`target`
    /// directories, skips those without `skill.json`, and validates every
    /// remaining manifest against `catalog` through
    /// [`SkillRegistry::register`]. Collects one [`SkillIssue`] per
    /// invalid skill and fails with [`SkillHostError::InvalidSkills`] if
    /// any occurred; otherwise returns the loaded host (possibly empty).
    pub fn from_vfs(vfs: &dyn Vfs, catalog: &ToolCatalog) -> Result<Self, SkillHostError> {
        let root = VfsPath::root();
        let entries = vfs.list_dir(&root).map_err(|source| SkillHostError::Vfs {
            path: root.as_str().to_owned(),
            source,
        })?;
        let mut dirs: Vec<String> = entries
            .into_iter()
            .filter(|entry| entry.kind == EntryKind::Dir)
            .map(|entry| entry.name)
            .filter(|name| !name.starts_with('.') && !SKIPPED_DIRS.contains(&name.as_str()))
            .collect();
        dirs.sort();

        let mut registry = SkillRegistry::new();
        let mut sources = BTreeMap::new();
        let mut issues = Vec::new();
        for dir in dirs {
            if let Some(issue) = load_skill_dir(vfs, catalog, &dir, &mut registry, &mut sources) {
                issues.push(issue);
            }
        }
        if !issues.is_empty() {
            issues.sort_by(|left, right| {
                left.path
                    .cmp(&right.path)
                    .then_with(|| left.message.cmp(&right.message))
            });
            return Err(SkillHostError::InvalidSkills(issues));
        }
        Ok(Self { registry, sources })
    }

    /// The loaded skill registry (sorted by skill name).
    #[must_use]
    pub fn registry(&self) -> &SkillRegistry {
        &self.registry
    }

    /// The manifest registered as `name`, if any.
    #[must_use]
    pub fn manifest(&self, name: &str) -> Option<&SkillManifest> {
        self.registry.get(name)
    }

    /// Loaded skill names, sorted (the registry's key order).
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.registry
            .list()
            .into_iter()
            .map(|manifest| manifest.name.clone())
            .collect()
    }

    /// Number of loaded skills.
    #[must_use]
    pub fn len(&self) -> usize {
        self.registry.len()
    }

    /// Whether no skills were loaded (a valid empty host).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.registry.is_empty()
    }

    /// Source metadata for `name`, if loaded.
    #[must_use]
    pub fn source(&self, name: &str) -> Option<&SkillSource> {
        self.sources.get(name)
    }

    /// Builds a [`SkillConfig`] activating `active` in order against a
    /// fresh [`Arc`] snapshot of this host's registry
    /// (`Arc::new(self.registry.clone())`).
    ///
    /// Equivalent to [`SkillConfig::new`] with that snapshot: active
    /// names are not validated here. An unknown name
    /// fails at run start (`ProtocolError::UnknownSkill`), and duplicate
    /// names activate once (first occurrence wins), exactly as the
    /// protocol crate documents.
    #[must_use]
    pub fn skill_config(&self, active: &[&str]) -> SkillConfig {
        let active = active.iter().map(|name| (*name).to_owned()).collect();
        SkillConfig::new(Arc::new(self.registry.clone()), active)
    }
}

/// Validates a discovered directory name and derives its virtual manifest
/// path. Defends against a custom `Vfs` returning an invalid component.
fn skill_paths(dir: &str) -> Result<(VfsPath, VfsPath), SkillIssue> {
    let dir_path = match VfsPath::parse(dir) {
        Ok(path) if !path.is_root() && path.components().count() == 1 => path,
        Ok(_) => {
            return Err(SkillIssue {
                path: dir.to_owned(),
                message: "invalid skill directory name: expected a single path component"
                    .to_owned(),
            });
        }
        Err(error) => {
            return Err(SkillIssue {
                path: dir.to_owned(),
                message: format!("invalid skill directory name: {error}"),
            });
        }
    };
    let manifest_path = VfsPath::parse(&format!("{}/{}", dir_path.as_str(), MANIFEST_FILE_NAME))
        .map_err(|error| SkillIssue {
            path: dir.to_owned(),
            message: format!("invalid manifest path: {error}"),
        })?;
    Ok((dir_path, manifest_path))
}

/// Resolves the prompt body from either inline `system_prompt` or
/// `system_prompt_file` relative to the skill directory (containment via
/// [`VfsPath::parse`]).
fn resolve_prompt(
    vfs: &dyn Vfs,
    dir_path: &VfsPath,
    manifest_virtual_path: &str,
    inline: Option<String>,
    prompt_file_raw: Option<String>,
) -> Result<(String, Option<VfsPath>), SkillIssue> {
    let issue = |message: String| SkillIssue {
        path: manifest_virtual_path.to_owned(),
        message,
    };
    match (inline, prompt_file_raw) {
        (Some(prompt), None) => Ok((prompt, None)),
        (None, Some(raw_relative)) => {
            let relative = match VfsPath::parse(&raw_relative) {
                Ok(path) if !path.is_root() => path,
                Ok(_) => {
                    return Err(issue(
                        "system_prompt_file must name a file inside the skill directory".to_owned(),
                    ));
                }
                Err(error) => {
                    return Err(issue(format!("invalid system_prompt_file: {error}")));
                }
            };
            let prompt_path =
                VfsPath::parse(&format!("{}/{}", dir_path.as_str(), relative.as_str()))
                    .map_err(|error| issue(format!("invalid system_prompt_file path: {error}")))?;
            let prompt = vfs.read_to_string(&prompt_path).map_err(|error| {
                issue(format!(
                    "cannot read system_prompt_file {}: {error}",
                    prompt_path.as_str()
                ))
            })?;
            Ok((prompt, Some(prompt_path)))
        }
        (Some(_), Some(_)) => Err(issue(
            "skill.json must set exactly one of system_prompt or system_prompt_file".to_owned(),
        )),
        (None, None) => Err(issue(
            "skill.json must set one of system_prompt or system_prompt_file".to_owned(),
        )),
    }
}

/// Validates one top-level skill directory. Returns `None` when the
/// directory has no `skill.json` (ignored) or when the skill registered
/// successfully; returns `Some(issue)` for the first failure in
/// validation order.
fn load_skill_dir(
    vfs: &dyn Vfs,
    catalog: &ToolCatalog,
    dir: &str,
    registry: &mut SkillRegistry,
    sources: &mut BTreeMap<String, SkillSource>,
) -> Option<SkillIssue> {
    let (dir_path, manifest_path) = match skill_paths(dir) {
        Ok(paths) => paths,
        Err(issue) => return Some(issue),
    };
    let manifest_virtual_path = manifest_path.as_str().to_owned();

    let manifest_text = match vfs.read_to_string(&manifest_path) {
        Ok(text) => text,
        Err(VfsError::NotFound(_)) => return None,
        Err(error) => {
            return Some(SkillIssue {
                path: manifest_virtual_path,
                message: format!("cannot read manifest: {error}"),
            });
        }
    };

    let file: SkillFile = match serde_json::from_str(&manifest_text) {
        Ok(file) => file,
        Err(error) => {
            return Some(SkillIssue {
                path: manifest_virtual_path,
                message: format!("invalid JSON: {error}"),
            });
        }
    };

    let (system_prompt, prompt_file) = match resolve_prompt(
        vfs,
        &dir_path,
        &manifest_virtual_path,
        file.system_prompt,
        file.system_prompt_file,
    ) {
        Ok(resolved) => resolved,
        Err(issue) => return Some(issue),
    };

    let manifest = SkillManifest {
        name: file.name,
        description: file.description,
        system_prompt,
        tools: file.tools,
        version: file.version,
    };
    let skill_name = manifest.name.clone();
    if let Err(error) = registry.register(manifest, catalog) {
        return Some(SkillIssue {
            path: manifest_virtual_path,
            message: error.to_string(),
        });
    }
    sources.insert(
        skill_name,
        SkillSource {
            dir: dir_path.as_str().to_owned(),
            manifest_path,
            prompt_file,
        },
    );
    None
}
