//! Pure dependency-DAG tier checker for the Dabi Engine workspace.
//!
//! `xtask check-architecture` reads `cargo metadata --format-version 1
//! --no-deps --locked`, keeps workspace-internal normal dependencies, and
//! verifies that every crate depends only on crates in strictly earlier
//! ordering tiers (see [`TIER_TABLE`] and `ARCHITECTURE.md`).
//!
//! The checker is deterministic: packages and dependency lists are sorted and
//! deduplicated before analysis, and every reported list is sorted.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

/// Ordering tier for a workspace member.
///
/// A crate may depend only on crates with a strictly lower ordering value.
/// Ordered subtiers use distinct values (`2a` < `2b`, `3a` < `3b`), so a
/// sanctioned subtier edge passes while a same-subtier edge fails.
pub type Tier = u32;

/// Tier 0: contract leaves with no internal dependencies.
pub const TIER_0: Tier = 0;
/// Tier 1: engine fundamentals (ECS, jobs, reflection, platform, VFS, input).
pub const TIER_1: Tier = 10;
/// Tier 2a: stable data-contract leaves (ADR-0018).
pub const TIER_2A: Tier = 20;
/// Tier 2b: composite contracts over Tier 2a (ADR-0018).
pub const TIER_2B: Tier = 21;
/// Tier 3a: independent subsystem implementations.
pub const TIER_3A: Tier = 30;
/// Tier 3b: `dabi_ui`, ordered after Tier 3a (ADR-0012).
pub const TIER_3B: Tier = 31;
/// Tier 4: integration, resource lifecycle, runtime scheduling.
pub const TIER_4: Tier = 40;
/// Tier 5: tool services consuming earlier interfaces.
pub const TIER_5: Tier = 50;
/// Tier 6: applications, executables, and samples.
pub const TIER_6: Tier = 60;

/// All ordering tiers known to the checker, in ascending order.
pub const TIER_ORDER: &[Tier] = &[
    TIER_0, TIER_1, TIER_2A, TIER_2B, TIER_3A, TIER_3B, TIER_4, TIER_5, TIER_6,
];

/// Human-readable label (for example `"2a"` or `"3b"`) for an ordering tier.
pub fn tier_label(tier: Tier) -> &'static str {
    match tier {
        TIER_0 => "0",
        TIER_1 => "1",
        TIER_2A => "2a",
        TIER_2B => "2b",
        TIER_3A => "3a",
        TIER_3B => "3b",
        TIER_4 => "4",
        TIER_5 => "5",
        TIER_6 => "6",
        _ => "?",
    }
}

/// Canonical tier table for every workspace member (crates plus samples).
///
/// This list is manual and must stay in sync with root `Cargo.toml`
/// `[workspace] members` and `ARCHITECTURE.md`:
///
/// - a workspace member missing here fails the check as unregistered
///   (`add it to xtask tier table + ARCHITECTURE.md`);
/// - an entry here with no workspace package fails as a stale table entry.
///
/// Samples are Tier 6 applications like the workspace binaries. Planned
/// Tier-5 crates (`dabi_export`) are not listed until their package exists
/// in the workspace.
pub const TIER_TABLE: &[(&str, Tier)] = &[
    // Tier 0
    ("dabi_core", TIER_0),
    ("dabi_math", TIER_0),
    // Tier 1
    ("dabi_ecs", TIER_1),
    ("dabi_input", TIER_1),
    ("dabi_jobs", TIER_1),
    ("dabi_platform", TIER_1),
    ("dabi_reflect", TIER_1),
    ("dabi_vfs", TIER_1),
    // Tier 2a
    ("dabi_asset_types", TIER_2A),
    ("dabi_commands", TIER_2A),
    ("dabi_render_graph", TIER_2A),
    // Tier 2b
    ("dabi_ai_protocol", TIER_2B),
    ("dabi_scene_types", TIER_2B),
    // Tier 3a
    ("dabi_anim", TIER_3A),
    ("dabi_assets", TIER_3A),
    ("dabi_audio", TIER_3A),
    ("dabi_game_ai", TIER_3A),
    ("dabi_import", TIER_3A),
    ("dabi_net", TIER_3A),
    ("dabi_physics", TIER_3A),
    ("dabi_plugin", TIER_3A),
    ("dabi_render", TIER_3A),
    ("dabi_script", TIER_3A),
    // Tier 3b
    ("dabi_ui", TIER_3B),
    // Tier 4
    ("dabi_cook", TIER_4),
    ("dabi_scene", TIER_4),
    // Tier 5
    ("dabi_copilot", TIER_5),
    ("dabi_skill_host", TIER_5),
    // Tier 6 (applications + samples)
    ("action_3d", TIER_6),
    ("ai_game_builder", TIER_6),
    ("arena_mp", TIER_6),
    ("asset_gallery", TIER_6),
    ("dabi_cli", TIER_6),
    ("dabi_editor", TIER_6),
    ("dabi_import_worker", TIER_6),
    ("dabi_runtime", TIER_6),
    ("mobile_casual", TIER_6),
    ("platformer_2d", TIER_6),
    ("vehicle_drive", TIER_6),
];

/// Minimal dependency view of one workspace package used by [`check_graph`].
///
/// `normal_deps` contains only workspace-internal normal dependencies;
/// dev/build dependencies and external crates are filtered out while parsing
/// `cargo metadata` (see [`parse_metadata_json`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PkgDeps {
    /// Package name (workspace member).
    pub name: String,
    /// Names of workspace-internal normal dependencies.
    pub normal_deps: Vec<String>,
}

/// One dependency-direction violation: `crate_name` depends on `dep_name`
/// whose tier order is not strictly earlier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Violation {
    /// Depending crate name.
    pub crate_name: String,
    /// Ordering tier of the depending crate.
    pub crate_tier: Tier,
    /// Dependency crate name.
    pub dep_name: String,
    /// Ordering tier of the dependency.
    pub dep_tier: Tier,
}

impl Violation {
    /// Canonical one-line report (`VIOLATION <crate> (tier X) -> <dep> (tier Y)`).
    pub fn line(&self) -> String {
        format!(
            "VIOLATION {} (tier {}) -> {} (tier {})",
            self.crate_name,
            tier_label(self.crate_tier),
            self.dep_name,
            tier_label(self.dep_tier)
        )
    }
}

/// Deterministic result of checking the workspace graph against a tier table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckReport {
    /// Workspace members missing from the tier table, sorted by name.
    pub unregistered: Vec<String>,
    /// Tier-table entries with no matching workspace member, sorted by name.
    pub missing_from_workspace: Vec<String>,
    /// Dependency edges violating strict tier order, sorted by crate then dep.
    pub violations: Vec<Violation>,
    /// Count of registered workspace members per ordering tier. Every tier in
    /// [`TIER_ORDER`] (plus any extra tier present in the table) is present,
    /// including zero counts.
    pub tier_counts: BTreeMap<Tier, usize>,
    /// Number of workspace members inspected.
    pub member_count: usize,
    /// Number of workspace-internal normal-dependency edges inspected.
    pub edge_count: usize,
}

impl CheckReport {
    /// True iff there are no unregistered members, no stale table entries,
    /// and no tier-order violations.
    pub fn is_ok(&self) -> bool {
        self.unregistered.is_empty()
            && self.missing_from_workspace.is_empty()
            && self.violations.is_empty()
    }

    /// Total number of reported problems (unregistered + stale + violations).
    pub fn issue_count(&self) -> usize {
        self.unregistered.len() + self.missing_from_workspace.len() + self.violations.len()
    }
}

/// Check a workspace dependency graph against a tier table.
///
/// Rules:
///
/// 1. Every package in `packages` must be registered in `table` (otherwise it
///    is reported in [`CheckReport::unregistered`]).
/// 2. Every entry in `table` must exist in `packages` (otherwise it is
///    reported in [`CheckReport::missing_from_workspace`]).
/// 3. For every workspace-internal normal dependency, the dependency's tier
///    must be strictly lower than the dependent crate's tier. Same-tier and
///    self-dependency edges are violations.
///
/// Packages and edges are canonicalized (sorted/deduplicated) before checking,
/// so the report is independent of input order.
pub fn check_graph(packages: &[PkgDeps], table: &[(&str, Tier)]) -> CheckReport {
    let tiers: BTreeMap<&str, Tier> = table.iter().copied().collect();

    // Merge duplicate package entries and deduplicate/sort edges.
    let mut graph: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for package in packages {
        let entry = graph.entry(package.name.as_str()).or_default();
        for dep in &package.normal_deps {
            entry.insert(dep.as_str());
        }
    }

    let unregistered: Vec<String> = graph
        .keys()
        .filter(|name| !tiers.contains_key(**name))
        .map(|name| (*name).to_owned())
        .collect();

    let missing_from_workspace: Vec<String> = tiers
        .keys()
        .filter(|name| !graph.contains_key(**name))
        .map(|name| (*name).to_owned())
        .collect();

    let mut tier_counts: BTreeMap<Tier, usize> = TIER_ORDER.iter().map(|&t| (t, 0)).collect();
    for &tier in tiers.values() {
        tier_counts.entry(tier).or_insert(0);
    }
    for name in graph.keys() {
        if let Some(&tier) = tiers.get(*name) {
            *tier_counts.entry(tier).or_insert(0) += 1;
        }
    }

    let mut violations = Vec::new();
    let mut edge_count = 0usize;
    for (crate_name, deps) in &graph {
        let Some(&crate_tier) = tiers.get(*crate_name) else {
            // Unregistered crate already reported; its edges cannot be tier-checked.
            continue;
        };
        for &dep_name in deps {
            let Some(&dep_tier) = tiers.get(dep_name) else {
                // External dependency or an unregistered workspace member
                // (already reported above): no tier order to check.
                continue;
            };
            edge_count += 1;
            if dep_tier >= crate_tier {
                violations.push(Violation {
                    crate_name: (*crate_name).to_owned(),
                    crate_tier,
                    dep_name: dep_name.to_owned(),
                    dep_tier,
                });
            }
        }
    }
    violations.sort();

    CheckReport {
        unregistered,
        missing_from_workspace,
        violations,
        tier_counts,
        member_count: graph.len(),
        edge_count,
    }
}

/// Extract workspace package dependencies from `cargo metadata --no-deps` JSON.
///
/// Keeps only workspace-internal normal dependencies (`kind` null or
/// `"normal"`); dev (`"dev"`) and build (`"build"`) dependencies and external
/// crates are dropped. Packages and dependency lists are sorted and
/// deduplicated for deterministic downstream checking.
///
/// Workspace members are selected through `workspace_members` package ids when
/// that array is present; otherwise all packages in the JSON are treated as
/// workspace members.
pub fn parse_metadata_json(json_text: &str) -> Result<Vec<PkgDeps>, String> {
    use serde_json::Value;

    let root: Value = serde_json::from_str(json_text)
        .map_err(|err| format!("invalid cargo metadata JSON: {err}"))?;
    let packages = root
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| "cargo metadata JSON is missing the `packages` array".to_owned())?;

    let member_ids: Option<BTreeSet<&str>> = root
        .get("workspace_members")
        .and_then(Value::as_array)
        .map(|ids| ids.iter().filter_map(Value::as_str).collect());

    let mut selected: Vec<(&str, &Value)> = Vec::new();
    for package in packages {
        if let Some(ids) = &member_ids {
            let id = package.get("id").and_then(Value::as_str);
            match id {
                Some(id) if ids.contains(id) => {}
                _ => continue,
            }
        }
        let name = package
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "cargo metadata package is missing a string `name`".to_owned())?;
        selected.push((name, package));
    }

    let names: BTreeSet<&str> = selected.iter().map(|(name, _)| *name).collect();
    let mut result = Vec::with_capacity(selected.len());
    for (name, package) in selected {
        let deps_value = package
            .get("dependencies")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("cargo metadata package `{name}` is missing `dependencies`"))?;
        let mut normal_deps: BTreeSet<&str> = BTreeSet::new();
        for dep in deps_value {
            let kind_is_normal = match dep.get("kind") {
                None | Some(Value::Null) => true,
                Some(Value::String(kind)) => kind == "normal",
                Some(_) => false,
            };
            if !kind_is_normal {
                continue;
            }
            let Some(dep_name) = dep.get("name").and_then(Value::as_str) else {
                return Err(format!(
                    "cargo metadata package `{name}` has a dependency without a string `name`"
                ));
            };
            if names.contains(dep_name) {
                normal_deps.insert(dep_name);
            }
        }
        result.push(PkgDeps {
            name: name.to_owned(),
            normal_deps: normal_deps.into_iter().map(str::to_owned).collect(),
        });
    }
    result.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pkg(name: &str, deps: &[&str]) -> PkgDeps {
        PkgDeps {
            name: name.to_owned(),
            normal_deps: deps.iter().map(|dep| (*dep).to_owned()).collect(),
        }
    }

    const TEST_TABLE: &[(&str, Tier)] = &[
        ("core", TIER_0),
        ("util", TIER_0),
        ("ecs", TIER_1),
        ("asset_types", TIER_2A),
        ("commands", TIER_2A),
        ("scene_types", TIER_2B),
        ("ai_protocol", TIER_2B),
        ("render", TIER_3A),
        ("ui", TIER_3B),
        ("scene", TIER_4),
        ("service", TIER_5),
        ("cli", TIER_6),
    ];

    fn valid_chain() -> Vec<PkgDeps> {
        vec![
            pkg("core", &[]),
            pkg("util", &[]),
            pkg("ecs", &["core"]),
            pkg("asset_types", &["core"]),
            pkg("commands", &["core"]),
            pkg("scene_types", &["asset_types"]),
            pkg("ai_protocol", &["commands"]),
            pkg("render", &["asset_types", "core"]),
            pkg("ui", &["render"]),
            pkg("scene", &["scene_types", "asset_types"]),
            pkg("service", &["scene", "ai_protocol"]),
            pkg("cli", &["service", "scene", "ui"]),
        ]
    }

    #[test]
    fn valid_chain_passes_with_tier_distribution() {
        let report = check_graph(&valid_chain(), TEST_TABLE);
        assert!(report.is_ok(), "unexpected issues: {report:?}");
        assert_eq!(report.issue_count(), 0);
        assert!(report.unregistered.is_empty());
        assert!(report.missing_from_workspace.is_empty());
        assert!(report.violations.is_empty());
        assert_eq!(report.member_count, 12);
        assert_eq!(report.edge_count, 15);
        assert_eq!(report.tier_counts.len(), TIER_ORDER.len());
        assert_eq!(report.tier_counts.get(&TIER_0), Some(&2));
        assert_eq!(report.tier_counts.get(&TIER_1), Some(&1));
        assert_eq!(report.tier_counts.get(&TIER_2A), Some(&2));
        assert_eq!(report.tier_counts.get(&TIER_2B), Some(&2));
        assert_eq!(report.tier_counts.get(&TIER_3A), Some(&1));
        assert_eq!(report.tier_counts.get(&TIER_3B), Some(&1));
        assert_eq!(report.tier_counts.get(&TIER_4), Some(&1));
        assert_eq!(report.tier_counts.get(&TIER_5), Some(&1));
        assert_eq!(report.tier_counts.get(&TIER_6), Some(&1));
    }

    #[test]
    fn ordered_subtiers_are_allowed() {
        let table = [
            ("asset_types", TIER_2A),
            ("scene_types", TIER_2B),
            ("render", TIER_3A),
            ("ui", TIER_3B),
        ];
        let packages = [
            pkg("asset_types", &[]),
            pkg("scene_types", &["asset_types"]),
            pkg("render", &["asset_types"]),
            pkg("ui", &["render"]),
        ];
        let report = check_graph(&packages, &table);
        assert!(report.is_ok(), "unexpected issues: {report:?}");
        assert_eq!(report.edge_count, 3);
    }

    #[test]
    fn same_tier_edge_is_violation() {
        let table = [("asset_types", TIER_2A), ("commands", TIER_2A)];
        let packages = [pkg("asset_types", &[]), pkg("commands", &["asset_types"])];
        let report = check_graph(&packages, &table);
        assert!(!report.is_ok());
        assert_eq!(report.violations.len(), 1);
        assert_eq!(
            report.violations[0].line(),
            "VIOLATION commands (tier 2a) -> asset_types (tier 2a)"
        );
        assert_eq!(report.issue_count(), 1);
        assert!(report.unregistered.is_empty());
        assert!(report.missing_from_workspace.is_empty());
    }

    #[test]
    fn tier_2a_depending_on_tier_2b_is_violation() {
        let table = [("asset_types", TIER_2A), ("scene_types", TIER_2B)];
        let packages = [
            pkg("asset_types", &["scene_types"]),
            pkg("scene_types", &[]),
        ];
        let report = check_graph(&packages, &table);
        assert_eq!(report.violations.len(), 1);
        assert_eq!(
            report.violations[0].line(),
            "VIOLATION asset_types (tier 2a) -> scene_types (tier 2b)"
        );
    }

    #[test]
    fn upward_edge_to_later_tier_is_violation() {
        let table = [("core", TIER_0), ("ecs", TIER_1), ("render", TIER_3A)];
        let packages = [
            pkg("core", &[]),
            pkg("ecs", &["render"]),
            pkg("render", &[]),
        ];
        let report = check_graph(&packages, &table);
        assert_eq!(report.violations.len(), 1);
        assert_eq!(
            report.violations[0].line(),
            "VIOLATION ecs (tier 1) -> render (tier 3a)"
        );
    }

    #[test]
    fn self_dependency_is_violation() {
        let table = [("core", TIER_0)];
        let packages = [pkg("core", &["core"])];
        let report = check_graph(&packages, &table);
        assert_eq!(report.violations.len(), 1);
        assert_eq!(
            report.violations[0].line(),
            "VIOLATION core (tier 0) -> core (tier 0)"
        );
    }

    #[test]
    fn unknown_workspace_member_is_error() {
        let table = [("core", TIER_0)];
        let packages = [pkg("core", &[]), pkg("mystery", &["core"])];
        let report = check_graph(&packages, &table);
        assert_eq!(report.unregistered, vec!["mystery".to_owned()]);
        assert!(report.missing_from_workspace.is_empty());
        assert!(report.violations.is_empty());
        assert!(!report.is_ok());
        assert_eq!(report.issue_count(), 1);
        // Only registered workspace members appear in the tier distribution.
        assert_eq!(report.tier_counts.get(&TIER_0), Some(&1));
        assert_eq!(report.member_count, 2);
        // The unregistered crate's edge has no tier to validate.
        assert_eq!(report.edge_count, 0);
    }

    #[test]
    fn edge_to_unknown_workspace_member_is_not_misreported_as_violation() {
        let table = [("core", TIER_0)];
        let packages = [pkg("core", &["mystery"]), pkg("mystery", &[])];
        let report = check_graph(&packages, &table);
        assert_eq!(report.unregistered, vec!["mystery".to_owned()]);
        assert!(report.violations.is_empty());
        assert_eq!(report.edge_count, 0);
        assert!(!report.is_ok());
    }

    #[test]
    fn registered_but_missing_crate_is_error() {
        let table = [("core", TIER_0), ("ghost", TIER_1)];
        let packages = [pkg("core", &[])];
        let report = check_graph(&packages, &table);
        assert_eq!(report.missing_from_workspace, vec!["ghost".to_owned()]);
        assert!(report.unregistered.is_empty());
        assert!(report.violations.is_empty());
        assert!(!report.is_ok());
        assert_eq!(report.issue_count(), 1);
        assert_eq!(report.tier_counts.get(&TIER_1), Some(&0));
    }

    #[test]
    fn external_dep_name_in_graph_is_ignored() {
        let table = [("core", TIER_0)];
        let packages = [pkg("core", &["serde_json"])];
        let report = check_graph(&packages, &table);
        assert!(report.is_ok(), "unexpected issues: {report:?}");
        assert_eq!(report.edge_count, 0);
    }

    #[test]
    fn metadata_parser_keeps_only_workspace_normal_deps() {
        let raw = json!({
            "packages": [
                {
                    "id": "app",
                    "name": "app",
                    "dependencies": [
                        {"name": "ecs", "kind": "dev"},
                        {"name": "tool", "kind": "build"},
                        {"name": "external_crate", "kind": null},
                        {"name": "core", "kind": "normal"}
                    ]
                },
                {
                    "id": "core",
                    "name": "core",
                    "dependencies": [
                        {"name": "external_crate", "kind": null},
                        {"name": "top", "kind": "dev"},
                        {"name": "top", "kind": "build"}
                    ]
                },
                {
                    "id": "ecs",
                    "name": "ecs",
                    "dependencies": [
                        {"name": "core", "kind": null},
                        {"name": "core", "kind": "dev"}
                    ]
                },
                {
                    "id": "tool",
                    "name": "tool",
                    "dependencies": []
                },
                {
                    "id": "top",
                    "name": "top",
                    "dependencies": [{"name": "ecs", "kind": "normal"}]
                },
                {
                    "id": "ghost",
                    "name": "ghost",
                    "dependencies": [{"name": "core", "kind": null}]
                }
            ],
            "workspace_members": ["app", "core", "ecs", "tool", "top"]
        })
        .to_string();

        let parsed = parse_metadata_json(&raw).expect("valid metadata fixture");
        assert_eq!(
            parsed,
            vec![
                pkg("app", &["core"]),
                pkg("core", &[]),
                pkg("ecs", &["core"]),
                pkg("tool", &[]),
                pkg("top", &["ecs"]),
            ]
        );

        // Dev/build edges from low-tier crates to higher-tier crates are
        // ignored; the normal edges define the checked graph.
        let table = [
            ("app", TIER_6),
            ("core", TIER_0),
            ("ecs", TIER_1),
            ("tool", TIER_2A),
            ("top", TIER_6),
        ];
        let report = check_graph(&parsed, &table);
        assert!(report.is_ok(), "unexpected issues: {report:?}");
        assert_eq!(report.edge_count, 3);
    }

    #[test]
    fn metadata_parser_rejects_malformed_input() {
        assert!(parse_metadata_json("not json").is_err());
        assert!(parse_metadata_json("{}").is_err());

        let missing_name = json!({
            "packages": [{"id": "x"}],
            "workspace_members": ["x"]
        })
        .to_string();
        assert!(parse_metadata_json(&missing_name).is_err());

        let missing_deps = json!({
            "packages": [{"id": "x", "name": "x"}],
            "workspace_members": ["x"]
        })
        .to_string();
        assert!(parse_metadata_json(&missing_deps).is_err());

        let bad_dep = json!({
            "packages": [{
                "id": "x",
                "name": "x",
                "dependencies": [{"kind": null}]
            }],
            "workspace_members": ["x"]
        })
        .to_string();
        assert!(parse_metadata_json(&bad_dep).is_err());
    }

    #[test]
    fn report_is_deterministic_for_shuffled_inputs_and_duplicate_edges() {
        let table = [
            ("a", TIER_1),
            ("b", TIER_1),
            ("core", TIER_0),
            ("top", TIER_2A),
        ];
        let canonical = [
            pkg("a", &["b", "core"]),
            pkg("b", &["a", "core"]),
            pkg("core", &[]),
            pkg("top", &["a", "b", "core"]),
        ];
        let shuffled = [
            pkg("top", &["core", "b", "a", "a"]),
            pkg("b", &["core", "a"]),
            pkg("a", &["core", "b", "core"]),
            pkg("core", &[]),
        ];

        let r1 = check_graph(&canonical, &table);
        let r2 = check_graph(&shuffled, &table);
        assert_eq!(r1, r2);
        assert_eq!(r1.edge_count, 7);
        let lines: Vec<String> = r1.violations.iter().map(Violation::line).collect();
        assert_eq!(
            lines,
            vec![
                "VIOLATION a (tier 1) -> b (tier 1)".to_owned(),
                "VIOLATION b (tier 1) -> a (tier 1)".to_owned(),
            ]
        );
    }

    #[test]
    fn tier_constants_follow_architecture_order() {
        assert_eq!(TIER_ORDER, &[0, 10, 20, 21, 30, 31, 40, 50, 60]);
        assert!(TIER_ORDER.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(
            TIER_ORDER
                .iter()
                .map(|&t| tier_label(t))
                .collect::<Vec<_>>(),
            vec!["0", "1", "2a", "2b", "3a", "3b", "4", "5", "6"]
        );
    }

    #[test]
    fn tier_table_entries_are_unique_and_use_known_tiers() {
        let mut names = BTreeSet::new();
        assert!(!TIER_TABLE.is_empty());
        for &(name, tier) in TIER_TABLE {
            assert!(names.insert(name), "duplicate TIER_TABLE entry: {name}");
            assert!(
                TIER_ORDER.contains(&tier),
                "TIER_TABLE entry {name} uses unknown tier order {tier}"
            );
            assert_ne!(tier_label(tier), "?");
        }
    }
}
