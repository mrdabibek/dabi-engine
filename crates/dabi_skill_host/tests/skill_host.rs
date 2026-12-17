//! Integration tests for the Tier-5 skill host: deterministic discovery
//! over `MemVfs` and real-directory `FsVfs`, strict manifest parsing,
//! catalog validation through `SkillRegistry::register`, prompt-file
//! containment, aggregated issues, and `SkillConfig` construction.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_ai_protocol::{ProtocolError, SkillConfig, SkillManifest, SkillRegistry, default_catalog};
use dabi_skill_host::{SkillHost, SkillHostError, SkillIssue, SkillSource};
use dabi_vfs::{MemVfs, Vfs, VfsError, VfsPath};
use serde_json::{Value, json};

fn write_text(vfs: &dyn Vfs, path: &str, text: &str) {
    let path = VfsPath::parse(path).expect("fixture path parses");
    vfs.write_atomic(&path, text.as_bytes())
        .expect("fixture write succeeds");
}

fn manifest_json(
    name: &str,
    description: &str,
    system_prompt: &str,
    tools: &[&str],
    version: &str,
) -> String {
    json!({
        "name": name,
        "description": description,
        "system_prompt": system_prompt,
        "tools": tools,
        "version": version,
    })
    .to_string()
}

fn invalid_issues(error: SkillHostError) -> Vec<SkillIssue> {
    match error {
        SkillHostError::InvalidSkills(issues) => issues,
        other => panic!("expected InvalidSkills, got {other:?}"),
    }
}

fn vfs_path(raw: &str) -> VfsPath {
    VfsPath::parse(raw).expect("virtual path parses")
}

#[test]
fn mem_loads_two_skills_sorted_with_manifests_preserved() {
    let vfs = MemVfs::new();
    let catalog = default_catalog();
    // Written in reverse directory order; directory names differ from
    // skill names so both sorting keys are observable.
    write_text(
        &vfs,
        "z-dir/skill.json",
        &manifest_json(
            "alpha",
            "Alpha skill",
            "PROMPT ALPHA\nline two",
            &["project.search", "project.describe"],
            "1.0.0",
        ),
    );
    write_text(
        &vfs,
        "a-dir/skill.json",
        &manifest_json(
            "zeta",
            "Zeta skill",
            "PROMPT ZETA",
            &["scene.inspect", "scene.plan"],
            "2.1.0",
        ),
    );

    let host = SkillHost::from_vfs(&vfs, &catalog).expect("both skills are valid");
    assert_eq!(host.len(), 2);
    assert!(!host.is_empty());
    assert_eq!(host.names(), vec!["alpha".to_owned(), "zeta".to_owned()]);
    let registry_names: Vec<&str> = host
        .registry()
        .list()
        .iter()
        .map(|manifest| manifest.name.as_str())
        .collect();
    assert_eq!(registry_names, ["alpha", "zeta"]);

    let alpha = host.manifest("alpha").expect("alpha loaded");
    assert_eq!(
        alpha,
        &SkillManifest {
            name: "alpha".to_owned(),
            description: "Alpha skill".to_owned(),
            system_prompt: "PROMPT ALPHA\nline two".to_owned(),
            tools: vec!["project.search".to_owned(), "project.describe".to_owned(),],
            version: "1.0.0".to_owned(),
        }
    );
    let zeta = host.manifest("zeta").expect("zeta loaded");
    assert_eq!(zeta.description, "Zeta skill");
    assert_eq!(zeta.system_prompt, "PROMPT ZETA");
    assert_eq!(
        zeta.tools,
        vec!["scene.inspect".to_owned(), "scene.plan".to_owned()]
    );
    assert_eq!(zeta.version, "2.1.0");

    assert_eq!(
        host.source("alpha"),
        Some(&SkillSource {
            dir: "z-dir".to_owned(),
            manifest_path: vfs_path("z-dir/skill.json"),
            prompt_file: None,
        })
    );
    assert_eq!(
        host.source("zeta"),
        Some(&SkillSource {
            dir: "a-dir".to_owned(),
            manifest_path: vfs_path("a-dir/skill.json"),
            prompt_file: None,
        })
    );
    assert_eq!(host.source("missing"), None);
    assert_eq!(host.manifest("missing"), None);
    assert_eq!(host.registry().get("alpha"), Some(alpha));
}

#[test]
fn mem_unknown_tool_is_reported_with_manifest_path_and_first_unknown() {
    let vfs = MemVfs::new();
    let catalog = default_catalog();
    write_text(
        &vfs,
        "bad/skill.json",
        &manifest_json(
            "bad",
            "Bad skill",
            "PROMPT",
            &["scene.inspect", "scene.explode", "also.bogus"],
            "1.0.0",
        ),
    );
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("unknown tool must fail load"),
    );
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].path, "bad/skill.json");
    assert!(issues[0].message.contains("bad"), "{}", issues[0].message);
    assert!(
        issues[0].message.contains("scene.explode"),
        "{}",
        issues[0].message
    );
    assert!(
        !issues[0].message.contains("also.bogus"),
        "only the first unknown tool is reported: {}",
        issues[0].message
    );
}

#[test]
fn mem_invalid_json_and_missing_required_fields_are_issues() {
    let catalog = default_catalog();

    let vfs = MemVfs::new();
    write_text(&vfs, "broken/skill.json", "{ not json");
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("malformed JSON must fail load"),
    );
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].path, "broken/skill.json");
    assert!(
        issues[0].message.starts_with("invalid JSON:"),
        "{}",
        issues[0].message
    );

    let base = json!({
        "name": "complete",
        "description": "D",
        "system_prompt": "P",
        "tools": ["scene.inspect"],
        "version": "1",
    });
    for field in ["name", "description", "tools", "version"] {
        let mut object = base.clone();
        object
            .as_object_mut()
            .expect("fixture is an object")
            .remove(field);
        let vfs = MemVfs::new();
        write_text(&vfs, "dir/skill.json", &object.to_string());
        let issues = invalid_issues(
            SkillHost::from_vfs(&vfs, &catalog)
                .expect_err("manifest missing a required field must fail"),
        );
        assert_eq!(issues.len(), 1, "missing {field}");
        assert_eq!(issues[0].path, "dir/skill.json", "missing {field}");
        assert!(
            issues[0]
                .message
                .contains(&format!("missing field `{field}`")),
            "missing {field}: {}",
            issues[0].message
        );
    }

    // `system_prompt` is one of the two mutually exclusive prompt
    // sources rather than a plain required field: absent both is the
    // prompt-selection error.
    let mut object = base.clone();
    object
        .as_object_mut()
        .expect("fixture is an object")
        .remove("system_prompt");
    let vfs = MemVfs::new();
    write_text(&vfs, "dir/skill.json", &object.to_string());
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("missing prompt source must fail"),
    );
    assert!(
        issues[0]
            .message
            .contains("one of system_prompt or system_prompt_file"),
        "{}",
        issues[0].message
    );
}

#[test]
fn mem_unknown_extra_field_is_rejected() {
    let catalog = default_catalog();
    for extra in ["extra", "systemPrompt", "allowed_tools"] {
        let mut object = json!({
            "name": "strict",
            "description": "D",
            "system_prompt": "P",
            "tools": ["scene.inspect"],
            "version": "1",
        });
        object[extra] = json!(true);
        let vfs = MemVfs::new();
        write_text(&vfs, "strict/skill.json", &object.to_string());
        let issues = invalid_issues(
            SkillHost::from_vfs(&vfs, &catalog)
                .expect_err("unknown manifest field must be rejected"),
        );
        assert_eq!(issues.len(), 1, "extra {extra}");
        assert_eq!(issues[0].path, "strict/skill.json", "extra {extra}");
        assert!(
            issues[0]
                .message
                .contains(&format!("unknown field `{extra}`")),
            "extra {extra}: {}",
            issues[0].message
        );
    }
}

#[test]
fn mem_registry_rejects_empty_name_and_empty_prompts() {
    let catalog = default_catalog();
    for name in ["", "   ", "\t\n"] {
        let vfs = MemVfs::new();
        write_text(
            &vfs,
            "empty-name/skill.json",
            &manifest_json(name, "D", "P", &[], "1"),
        );
        let issues = invalid_issues(
            SkillHost::from_vfs(&vfs, &catalog).expect_err("empty name must fail load"),
        );
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].path, "empty-name/skill.json");
        assert_eq!(issues[0].message, "empty skill name");
    }
    for prompt in ["", "  \t\n"] {
        let vfs = MemVfs::new();
        write_text(
            &vfs,
            "blank/skill.json",
            &manifest_json("blank", "D", prompt, &[], "1"),
        );
        let issues = invalid_issues(
            SkillHost::from_vfs(&vfs, &catalog).expect_err("empty prompt must fail load"),
        );
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].path, "blank/skill.json");
        assert_eq!(issues[0].message, "empty system prompt for skill: blank");
    }
}

#[test]
fn mem_duplicate_names_are_reported_for_later_sorted_directory() {
    let vfs = MemVfs::new();
    let catalog = default_catalog();
    // b-dir is written first, but a-dir sorts first and registers first.
    write_text(
        &vfs,
        "b-dir/skill.json",
        &manifest_json("dup", "Second", "PROMPT B", &[], "1"),
    );
    write_text(
        &vfs,
        "a-dir/skill.json",
        &manifest_json("dup", "First", "PROMPT A", &[], "1"),
    );
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("duplicate name must fail load"),
    );
    assert_eq!(
        issues,
        vec![SkillIssue {
            path: "b-dir/skill.json".to_owned(),
            message: "duplicate skill: dup".to_owned(),
        }]
    );
}

#[test]
fn mem_collects_all_invalid_skills_sorted_by_manifest_path() {
    let catalog = default_catalog();
    let vfs = MemVfs::new();
    write_text(
        &vfs,
        "c-unknown/skill.json",
        &manifest_json("c", "C", "P", &["bogus.tool"], "1"),
    );
    write_text(&vfs, "a-badjson/skill.json", "{");
    write_text(
        &vfs,
        "b-empty/skill.json",
        &manifest_json("", "B", "P", &[], "1"),
    );
    write_text(
        &vfs,
        "d-valid/skill.json",
        &manifest_json("valid-skill", "D", "PROMPT D", &["scene.inspect"], "1"),
    );

    let error = SkillHost::from_vfs(&vfs, &catalog).expect_err("three invalid skills fail load");
    let rendered = error.to_string();
    assert!(rendered.contains("3 invalid skill(s)"), "{rendered}");
    let positions: Vec<usize> = [
        "a-badjson/skill.json",
        "b-empty/skill.json",
        "c-unknown/skill.json",
    ]
    .iter()
    .map(|path| rendered.find(path).expect("issue path appears"))
    .collect();
    assert!(
        positions[0] < positions[1] && positions[1] < positions[2],
        "issues must render in sorted order: {rendered}"
    );

    let issues = invalid_issues(error);
    assert_eq!(issues.len(), 3);
    let paths: Vec<&str> = issues.iter().map(|issue| issue.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "a-badjson/skill.json",
            "b-empty/skill.json",
            "c-unknown/skill.json"
        ]
    );
    assert!(issues[0].message.starts_with("invalid JSON:"));
    assert_eq!(issues[1].message, "empty skill name");
    assert!(
        issues[2].message.contains("bogus.tool"),
        "{}",
        issues[2].message
    );
}

#[test]
fn mem_ignores_non_skill_entries_and_allows_empty_host() {
    let catalog = default_catalog();
    let empty = SkillHost::from_vfs(&MemVfs::new(), &catalog).expect("empty root is valid");
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.names(), Vec::<String>::new());
    assert_eq!(empty.registry().list(), Vec::<&SkillManifest>::new());
    assert_eq!(empty.manifest("anything"), None);
    assert_eq!(empty.source("anything"), None);

    let vfs = MemVfs::new();
    write_text(&vfs, "README.md", "readme");
    write_text(&vfs, "skill.json", "{ not a manifest at root");
    write_text(&vfs, "docs/notes.md", "notes");
    write_text(&vfs, "assets/icon.bin", "icon");
    write_text(&vfs, ".hidden/skill.json", "{ broken");
    write_text(&vfs, ".git/skill.json", "{ broken");
    write_text(&vfs, "target/skill.json", "{ broken");
    write_text(
        &vfs,
        "nested/deeper/skill.json",
        &manifest_json("nested-skill", "D", "P", &[], "1"),
    );
    write_text(
        &vfs,
        "real/skill.json",
        &manifest_json("real", "Real", "PROMPT", &[], "1"),
    );

    let host = SkillHost::from_vfs(&vfs, &catalog).expect("ignored entries do not fail load");
    assert_eq!(host.names(), vec!["real".to_owned()]);
    assert_eq!(
        host.manifest("real").expect("real loaded").tools,
        Vec::<String>::new()
    );
    assert_eq!(host.manifest("nested-skill"), None);
    assert_eq!(host.source("real").expect("real source").dir, "real");
}

#[test]
fn mem_prompt_file_is_read_from_skill_dir_and_tracked_in_source() {
    let vfs = MemVfs::new();
    let catalog = default_catalog();
    write_text(
        &vfs,
        "file-prompted/skill.json",
        &json!({
            "name": "file-prompted",
            "description": "Prompt from file",
            "system_prompt_file": "PROMPT.md",
            "tools": ["scene.inspect"],
            "version": "0.1.0",
        })
        .to_string(),
    );
    write_text(
        &vfs,
        "file-prompted/PROMPT.md",
        "You are a careful scene reviewer.\n",
    );
    write_text(
        &vfs,
        "nested-prompted/skill.json",
        &json!({
            "name": "nested-prompted",
            "description": "Nested prompt",
            "system_prompt_file": "prompts/main.md",
            "tools": [],
            "version": "0.1.0",
        })
        .to_string(),
    );
    write_text(
        &vfs,
        "nested-prompted/prompts/main.md",
        "Nested prompt body",
    );

    let host = SkillHost::from_vfs(&vfs, &catalog).expect("file-prompted skills load");
    assert_eq!(
        host.names(),
        vec!["file-prompted".to_owned(), "nested-prompted".to_owned()]
    );
    let first = host.manifest("file-prompted").expect("first loaded");
    assert_eq!(first.system_prompt, "You are a careful scene reviewer.\n");
    assert_eq!(first.tools, vec!["scene.inspect"]);
    let first_source = host.source("file-prompted").expect("first source");
    assert_eq!(first_source.dir, "file-prompted");
    assert_eq!(
        first_source.manifest_path,
        vfs_path("file-prompted/skill.json")
    );
    assert_eq!(
        first_source.prompt_file,
        Some(vfs_path("file-prompted/PROMPT.md"))
    );
    let second = host.manifest("nested-prompted").expect("second loaded");
    assert_eq!(second.system_prompt, "Nested prompt body");
    assert_eq!(
        host.source("nested-prompted")
            .expect("second source")
            .prompt_file,
        Some(vfs_path("nested-prompted/prompts/main.md"))
    );
}

#[test]
fn mem_prompt_file_selection_errors_are_issues() {
    let catalog = default_catalog();
    let manifest_with = |fields: Value| {
        let mut value = json!({
            "name": "prompt-case",
            "description": "D",
            "tools": [],
            "version": "1",
        });
        for (key, field_value) in fields.as_object().expect("fields object") {
            value[key] = field_value.clone();
        }
        value.to_string()
    };

    let vfs = MemVfs::new();
    write_text(
        &vfs,
        "both/skill.json",
        &manifest_with(json!({"system_prompt": "P", "system_prompt_file": "P.md"})),
    );
    write_text(&vfs, "both/P.md", "P2");
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("both prompt sources must fail"),
    );
    assert_eq!(issues[0].path, "both/skill.json");
    assert!(
        issues[0].message.contains("exactly one"),
        "{}",
        issues[0].message
    );

    let vfs = MemVfs::new();
    write_text(&vfs, "neither/skill.json", &manifest_with(json!({})));
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("no prompt source must fail"),
    );
    assert_eq!(issues[0].path, "neither/skill.json");
    assert!(
        issues[0]
            .message
            .contains("one of system_prompt or system_prompt_file"),
        "{}",
        issues[0].message
    );

    let vfs = MemVfs::new();
    write_text(
        &vfs,
        "missing/skill.json",
        &manifest_with(json!({"system_prompt_file": "PROMPT.md"})),
    );
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("missing prompt file must fail"),
    );
    assert_eq!(issues[0].path, "missing/skill.json");
    assert!(
        issues[0]
            .message
            .contains("cannot read system_prompt_file missing/PROMPT.md"),
        "{}",
        issues[0].message
    );
    assert!(
        issues[0].message.contains("not found"),
        "{}",
        issues[0].message
    );
}

#[test]
fn mem_prompt_file_containment_and_content_errors_are_issues() {
    let catalog = default_catalog();
    let manifest_with = |prompt_file: &str| {
        json!({
            "name": "prompt-case",
            "description": "D",
            "tools": [],
            "version": "1",
            "system_prompt_file": prompt_file,
        })
        .to_string()
    };

    for raw in [
        "../outside.md",
        "/etc/passwd",
        "prompts/../../outside.md",
        "a\\b.md",
        "",
        ".",
    ] {
        let vfs = MemVfs::new();
        write_text(&vfs, "unsafe/skill.json", &manifest_with(raw));
        write_text(&vfs, "outside.md", "SECRET");
        let issues = invalid_issues(
            SkillHost::from_vfs(&vfs, &catalog).expect_err("unsafe prompt path must fail"),
        );
        assert_eq!(issues.len(), 1, "raw {raw:?}");
        assert_eq!(issues[0].path, "unsafe/skill.json", "raw {raw:?}");
        assert!(
            issues[0].message.contains("system_prompt_file"),
            "raw {raw:?}: {}",
            issues[0].message
        );
        assert!(
            !issues[0].message.contains("SECRET"),
            "raw {raw:?}: traversal must never read the target: {}",
            issues[0].message
        );
    }

    let vfs = MemVfs::new();
    write_text(&vfs, "empty-file/skill.json", &manifest_with("EMPTY.md"));
    write_text(&vfs, "empty-file/EMPTY.md", " \n\t");
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("empty prompt body must fail"),
    );
    assert_eq!(issues[0].path, "empty-file/skill.json");
    assert_eq!(
        issues[0].message,
        "empty system prompt for skill: prompt-case"
    );

    let vfs = MemVfs::new();
    write_text(&vfs, "dir-prompt/skill.json", &manifest_with("prompt-dir"));
    write_text(&vfs, "dir-prompt/prompt-dir/file.md", "x");
    let issues = invalid_issues(
        SkillHost::from_vfs(&vfs, &catalog).expect_err("directory prompt path must fail"),
    );
    assert_eq!(issues[0].path, "dir-prompt/skill.json");
    assert!(
        issues[0].message.contains("is a directory"),
        "{}",
        issues[0].message
    );
}

#[test]
fn skill_config_shares_registry_and_leaves_activation_validation_to_runner() {
    let vfs = MemVfs::new();
    let catalog = default_catalog();
    write_text(
        &vfs,
        "alpha/skill.json",
        &manifest_json("alpha", "A", "PROMPT A", &["project.search"], "1"),
    );
    write_text(
        &vfs,
        "beta/skill.json",
        &manifest_json("beta", "B", "PROMPT B", &["scene.plan"], "1"),
    );
    let host = SkillHost::from_vfs(&vfs, &catalog).expect("valid skills");

    let config = host.skill_config(&["beta", "alpha", "beta"]);
    assert_eq!(
        config.active,
        vec!["beta".to_owned(), "alpha".to_owned(), "beta".to_owned()]
    );
    assert_eq!(config.registry.as_ref(), host.registry());
    let shared: Arc<SkillRegistry> = config.registry.clone();
    assert!(Arc::ptr_eq(&shared, &config.registry));
    let resolved = config
        .registry
        .resolve_active(&config.active)
        .expect("all names resolve");
    let resolved_names: Vec<&str> = resolved.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(resolved_names, ["beta", "alpha"]);
    assert_eq!(resolved[0].system_prompt, "PROMPT B");

    let unknown = host.skill_config(&["alpha", "nope"]);
    assert_eq!(unknown.active, vec!["alpha".to_owned(), "nope".to_owned()]);
    assert_eq!(
        unknown.registry.resolve_active(&unknown.active),
        Err(ProtocolError::UnknownSkill("nope".to_owned()))
    );

    let none = host.skill_config(&[]);
    assert_eq!(none.active, Vec::<String>::new());
    assert_eq!(
        none.registry
            .resolve_active(&[])
            .expect("empty active resolves"),
        Vec::<&SkillManifest>::new()
    );
    let direct = SkillConfig::new(Arc::new(host.registry().clone()), Vec::new());
    assert_eq!(direct.active, Vec::<String>::new());
}

#[test]
fn repeated_loads_are_identical_and_errors_repeat_in_same_order() {
    let catalog = default_catalog();
    let vfs = MemVfs::new();
    write_text(
        &vfs,
        "zeta/skill.json",
        &manifest_json("zeta", "Z", "PZ", &["scene.inspect"], "1"),
    );
    write_text(
        &vfs,
        "alpha/skill.json",
        &manifest_json("alpha", "A", "PA", &[], "2"),
    );
    let first = SkillHost::from_vfs(&vfs, &catalog).expect("load 1");
    let second = SkillHost::from_vfs(&vfs, &catalog).expect("load 2");
    assert_eq!(first, second);
    assert_eq!(first.names(), second.names());
    assert_eq!(first.source("alpha"), second.source("alpha"));

    let bad_vfs = MemVfs::new();
    write_text(&bad_vfs, "y/skill.json", "{");
    write_text(
        &bad_vfs,
        "x/skill.json",
        &manifest_json("", "D", "P", &[], "1"),
    );
    let first_error = SkillHost::from_vfs(&bad_vfs, &catalog).expect_err("err 1");
    let second_error = SkillHost::from_vfs(&bad_vfs, &catalog).expect_err("err 2");
    assert_eq!(first_error, second_error);
    let issues = invalid_issues(first_error);
    assert_eq!(
        issues
            .iter()
            .map(|issue| issue.path.as_str())
            .collect::<Vec<_>>(),
        ["x/skill.json", "y/skill.json"]
    );
}

#[test]
fn fs_vfs_loads_real_directory_and_reports_issues_from_disk() {
    let temp = TempRoot::new("load");
    let catalog = default_catalog();
    temp.write(
        "scene-planner/skill.json",
        &manifest_json(
            "scene-planner",
            "Plans scene edits",
            "INLINE PROMPT",
            &["scene.inspect", "scene.plan"],
            "1.0.0",
        ),
    );
    temp.write(
        "file-prompted/skill.json",
        &json!({
            "name": "file-prompted",
            "description": "Uses prompt file",
            "system_prompt_file": "PROMPT.md",
            "tools": ["project.search", "project.describe"],
            "version": "1.0.0",
        })
        .to_string(),
    );
    temp.write("file-prompted/PROMPT.md", "PROMPT FROM DISK");
    temp.write("README.md", "ignored root file");
    temp.write("docs/guide.md", "ignored directory without manifest");
    temp.write(".hidden/skill.json", "{ invalid");
    temp.write("target/skill.json", "{ invalid");

    let host = SkillHost::load(&temp.path, &catalog).expect("real files load");
    assert_eq!(
        host.names(),
        vec!["file-prompted".to_owned(), "scene-planner".to_owned()]
    );
    assert_eq!(host.len(), 2);
    let planner = host.manifest("scene-planner").expect("planner");
    assert_eq!(planner.system_prompt, "INLINE PROMPT");
    assert_eq!(
        planner.tools,
        vec!["scene.inspect".to_owned(), "scene.plan".to_owned()]
    );
    let file_prompted = host.manifest("file-prompted").expect("file-prompted");
    assert_eq!(file_prompted.system_prompt, "PROMPT FROM DISK");
    assert_eq!(
        host.source("file-prompted").expect("source").prompt_file,
        Some(vfs_path("file-prompted/PROMPT.md"))
    );
    assert_eq!(
        host.source("scene-planner").expect("source").manifest_path,
        vfs_path("scene-planner/skill.json")
    );

    temp.write(
        "broken/skill.json",
        &manifest_json("broken", "B", "P", &["nope.tool"], "1"),
    );
    let issues = invalid_issues(
        SkillHost::load(&temp.path, &catalog).expect_err("unknown tool fails on disk"),
    );
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].path, "broken/skill.json");
    assert!(
        issues[0].message.contains("nope.tool"),
        "{}",
        issues[0].message
    );
}

#[test]
fn fs_vfs_load_on_missing_or_non_directory_root_is_root_error() {
    let temp = TempRoot::new("root");
    let catalog = default_catalog();
    let missing = temp.path.join("missing");
    match SkillHost::load(&missing, &catalog).expect_err("missing root fails") {
        SkillHostError::Root { root, source } => {
            assert_eq!(root, missing.display().to_string());
            assert!(
                matches!(source, VfsError::InvalidRoot { .. }),
                "source: {source:?}"
            );
        }
        other => panic!("expected Root, got {other:?}"),
    }
    let file = temp.path.join("plain.txt");
    fs::write(&file, b"x").expect("write file");
    match SkillHost::load(&file, &catalog).expect_err("file root fails") {
        SkillHostError::Root { source, .. } => {
            assert!(
                matches!(source, VfsError::InvalidRoot { .. }),
                "source: {source:?}"
            );
        }
        other => panic!("expected Root, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn fs_vfs_skips_symlinked_skill_dirs_and_rejects_symlinked_prompt_file() {
    use std::os::unix::fs::symlink;

    let temp = TempRoot::new("symlink");
    let catalog = default_catalog();
    let outside = temp.path.join("outside");
    fs::create_dir_all(outside.join("escape")).expect("outside dir");
    fs::write(
        outside.join("escape/skill.json"),
        manifest_json("escaped", "Outside", "SECRET PROMPT", &[], "1"),
    )
    .expect("outside manifest");
    fs::write(outside.join("secret.md"), "SECRET").expect("outside secret");
    temp.write(
        "real/skill.json",
        &manifest_json("real", "Real", "REAL PROMPT", &[], "1"),
    );
    symlink(outside.join("escape"), temp.path.join("escape")).expect("dir symlink");

    let host = SkillHost::load(&temp.path, &catalog).expect("symlinked dir is skipped");
    assert_eq!(host.names(), vec!["real".to_owned()]);

    temp.write(
        "linked-prompt/skill.json",
        &json!({
            "name": "linked-prompt",
            "description": "D",
            "system_prompt_file": "PROMPT.md",
            "tools": [],
            "version": "1",
        })
        .to_string(),
    );
    symlink(
        outside.join("secret.md"),
        temp.path.join("linked-prompt/PROMPT.md"),
    )
    .expect("file symlink");
    let issues = invalid_issues(
        SkillHost::load(&temp.path, &catalog).expect_err("symlinked prompt file must fail"),
    );
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].path, "linked-prompt/skill.json");
    assert!(
        issues[0].message.contains("symlink"),
        "{}",
        issues[0].message
    );
    assert!(
        !issues[0].message.contains("SECRET"),
        "{}",
        issues[0].message
    );
}

/// Self-cleaning temporary directory for real-filesystem tests (no
/// `tempfile` dependency).
struct TempRoot {
    path: PathBuf,
}

impl TempRoot {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let sequence = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "dabi-skill-host-{label}-{}-{sequence}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp root");
        Self { path }
    }

    fn write(&self, relative: &str, content: &str) {
        let target = self.path.join(relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).expect("create fixture parent");
        }
        fs::write(&target, content).expect("write fixture file");
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
