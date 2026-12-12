//! Integration tests for the local keyword retriever
//! (`dabi_ai_protocol::retrieval`): fixture trees are built
//! under `std::env::temp_dir()` (unique subdir per test,
//! removed on drop) and cleaned up afterwards. No network is
//! involved — these tests never touch the provider/ureq path.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_ai_protocol::{ChatRole, Hit, RetrieveError, Retriever};

/// Monotonic counter making every fixture directory unique
/// even within one test-binary process run.
static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temporary fixture tree, removed from disk on drop.
struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let sequence = FIXTURE_COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let root = std::env::temp_dir().join(format!(
            "dabi-ai-retrieval-{name}-{}-{nanos}-{sequence}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("fixture root must be creatable");
        Self { root }
    }

    /// Write `content` to `relative` under the fixture root,
    /// creating parent directories as needed.
    fn write(&self, relative: &str, content: &str) -> PathBuf {
        let path = self.root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("fixture parent must be creatable");
        }
        fs::write(&path, content).expect("fixture file must be writable");
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The shared ranking fixture: one document containing all of
/// `wgpu rollback egui` (in `PROGRESS.md`, line 3), plus
/// documents containing only a subset of the terms.
fn ranking_fixture(name: &str) -> Fixture {
    let fixture = Fixture::new(name);
    fixture.write(
        "PROGRESS.md",
        "# Progress ledger\n\
         filler line before the match\n\
         wgpu rollback egui decision recorded here\n\
         trailing line after the match\n",
    );
    fixture.write(
        "docs/adr/0001-other.md",
        "# Other decision\nwgpu appears alone in this document with plenty of filler words around it\nmore filler words here\n",
    );
    fixture.write(
        "docs/research/egui-notes.md",
        "# Interface notes\negui appears alone in this one with similar filler\nand more filler text follows\n",
    );
    fixture.write(
        "crates/demo/src/lib.rs",
        "pub fn unrelated_symbol() {}\nstruct UnrelatedHolder {\n    field: u32,\n}\n",
    );
    fixture
}

#[test]
fn query_with_all_terms_ranks_matching_doc_first_with_snippet_lines() {
    let fixture = ranking_fixture("ranking");
    let retriever = Retriever::build(&fixture.root).expect("fixture root must build an index");

    let hits = retriever.retrieve("wgpu rollback egui", 10);

    assert!(!hits.is_empty(), "query must hit the fixture tree");
    let first = &hits[0];
    assert!(
        first.path.ends_with("PROGRESS.md"),
        "doc containing all query terms must rank first, got {}",
        first.path.display()
    );
    // Matched line is line 3; snippet is that line ±1 context.
    assert_eq!(first.start_line, 2, "snippet must start one line above");
    assert_eq!(first.end_line, 4, "snippet must end one line below");
    assert!(first.snippet.contains("filler line before the match"));
    assert!(
        first
            .snippet
            .contains("wgpu rollback egui decision recorded here")
    );
    assert!(first.snippet.contains("trailing line after the match"));
    assert!(first.score > 0.0, "hits must carry a positive score");
    // Every hit after the first scores no higher (ranked order).
    for pair in hits.windows(2) {
        assert!(
            pair[0].score >= pair[1].score,
            "hits must be in descending score order: {:?}",
            hits.iter().map(|hit| hit.score).collect::<Vec<_>>()
        );
    }
}

#[test]
fn k_is_respected_and_zero_k_returns_nothing() {
    let fixture = ranking_fixture("k-limit");
    let retriever = Retriever::build(&fixture.root).expect("fixture root must build an index");

    // The fixture has three documents matching "wgpu"/"egui"
    // subsets; more than one document matches these queries.
    assert_eq!(retriever.retrieve("wgpu", 0).len(), 0, "k = 0 -> no hits");
    assert_eq!(retriever.retrieve("wgpu", 1).len(), 1, "k = 1 -> one hit");
    assert_eq!(retriever.retrieve("wgpu", 2).len(), 2, "k = 2 -> two hits");
    let all = retriever.retrieve("wgpu", 100);
    assert!(all.len() >= 2, "large k returns every match, got {all:?}");
    assert!(all.len() <= 100);
}

#[test]
fn empty_and_tokenless_queries_return_no_hits() {
    let fixture = ranking_fixture("empty-query");
    let retriever = Retriever::build(&fixture.root).expect("fixture root must build an index");

    assert!(
        retriever.retrieve("", 10).is_empty(),
        "empty query -> empty"
    );
    assert!(
        retriever.retrieve("   \t  ", 10).is_empty(),
        "whitespace-only query -> empty"
    );
    assert!(
        retriever.retrieve("—!!!···", 10).is_empty(),
        "punctuation-only query tokenizes to nothing -> empty"
    );
}

#[test]
fn missing_root_is_an_error_not_an_empty_index() {
    let missing = std::env::temp_dir().join(format!(
        "dabi-ai-retrieval-missing-{}-{}",
        std::process::id(),
        FIXTURE_COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = fs::remove_dir_all(&missing);

    let error = Retriever::build(&missing).expect_err("missing root must be an error");
    assert_eq!(
        error,
        RetrieveError::MissingRoot {
            path: missing.clone()
        }
    );

    // A regular file as root is likewise an error.
    let fixture = Fixture::new("file-root");
    let file = fixture.write("PROGRESS.md", "# Progress\n");
    let error = Retriever::build(&file).expect_err("file root must be an error");
    assert_eq!(error, RetrieveError::NotDirectory { path: file.clone() });
}

#[test]
fn identical_builds_and_queries_are_fully_deterministic() {
    let fixture = ranking_fixture("determinism");
    let first = Retriever::build(&fixture.root).expect("fixture root must build an index");
    let second = Retriever::build(&fixture.root).expect("fixture root must build an index");

    let hits_first = first.retrieve("wgpu rollback egui", 10);
    let hits_second = second.retrieve("wgpu rollback egui", 10);
    let hits_repeat = first.retrieve("wgpu rollback egui", 10);

    assert_ne!(
        hits_first,
        Vec::<Hit>::new(),
        "determinism check needs hits"
    );
    assert_eq!(
        hits_first, hits_second,
        "building twice over identical input must rank identically"
    );
    assert_eq!(
        hits_first, hits_repeat,
        "retrieving twice from one index must rank identically"
    );
    let expected: Vec<Hit> = hits_first.clone();
    assert_eq!(expected, hits_first);
}

#[test]
fn absent_term_returns_empty_without_panicking() {
    let fixture = ranking_fixture("absent-term");
    let retriever = Retriever::build(&fixture.root).expect("fixture root must build an index");

    assert!(
        retriever.retrieve("zzzznopeabsent", 10).is_empty(),
        "term absent everywhere -> no hits"
    );
    assert!(
        !retriever.retrieve("zzzznopeabsent wgpu", 10).is_empty(),
        "absent terms must not suppress present-term matches"
    );
}

#[test]
fn rust_sources_index_symbol_lines_only() {
    let fixture = Fixture::new("rust-symbols");
    fixture.write(
        "crates/demo/src/lib.rs",
        "// quixotic appears in this comment only\n\
         pub fn quixotic_builder() {}\n\
         struct PlainHolder {\n    field: u32,\n}\n",
    );
    let retriever = Retriever::build(&fixture.root).expect("fixture root must build an index");

    // `quixotic` is indexed via the `pub fn` line; the best
    // line is line 2, so the snippet covers lines 1..=3.
    let hits = retriever.retrieve("quixotic", 5);
    assert_eq!(hits.len(), 1, "one Rust document must match: {hits:?}");
    assert!(hits[0].path.ends_with("lib.rs"));
    assert_eq!(hits[0].start_line, 1);
    assert_eq!(hits[0].end_line, 3);
    assert!(hits[0].snippet.contains("pub fn quixotic_builder"));

    // Tokenization splits on `_`/`ws`, and `struct` lines are
    // indexed: `PlainHolder` appears as one camel token.
    let hits = retriever.retrieve("plainholder", 5);
    assert_eq!(hits.len(), 1, "struct name must match: {hits:?}");
    assert!(hits[0].path.ends_with("lib.rs"));

    // `field` appears only in the struct body (not a symbol
    // line), so it must not be searchable.
    assert!(
        retriever.retrieve("field", 5).is_empty(),
        "Rust bodies are snippet context, not indexed text"
    );
}

#[test]
fn retrieval_context_renders_a_system_chat_message() {
    let fixture = ranking_fixture("context-message");
    let retriever = Retriever::build(&fixture.root).expect("fixture root must build an index");

    let context = retriever.context_for("wgpu rollback egui", 2);
    assert!(!context.is_empty());
    assert_eq!(context.query, "wgpu rollback egui");
    assert_eq!(context.len(), context.hits.len());

    let rendered = context.render();
    assert!(
        rendered.contains("wgpu rollback egui decision recorded here"),
        "rendered context must carry the snippet text:\n{rendered}"
    );
    assert!(
        rendered.contains("PROGRESS.md"),
        "rendered context must name the source file:\n{rendered}"
    );

    // The consumption hook: a system message a host pushes
    // onto `AiRunRequest.messages` before the provider call.
    let message = context.to_chat_message();
    assert_eq!(message.role, ChatRole::System);
    assert_eq!(message.content, rendered);
}

#[test]
fn real_repo_progress_md_is_found_for_a_verified_term() {
    // `greenfield` occurs in PROGRESS.md line 8 ("... not a
    // git repo → greenfield. ...") — verified by reading the
    // file; it is a historical ledger line that stays put.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let retriever = Retriever::build(&root).expect("real repo root must build an index");
    assert!(
        retriever.document_count() > 0,
        "real repo index must contain documents"
    );

    let hits = retriever.retrieve("greenfield", 10);
    assert!(!hits.is_empty(), "greenfield must match somewhere");
    assert!(
        hits.iter().any(|hit| hit
            .path
            .file_name()
            .is_some_and(|name| name == "PROGRESS.md")),
        "PROGRESS.md must be found for `greenfield`: {:?}",
        hits.iter()
            .map(|hit| hit.path.display().to_string())
            .collect::<Vec<_>>()
    );
    let progress_hit = hits
        .iter()
        .find(|hit| {
            hit.path
                .file_name()
                .is_some_and(|name| name == "PROGRESS.md")
        })
        .expect("PROGRESS.md hit checked above");
    assert!(
        progress_hit.snippet.to_lowercase().contains("greenfield"),
        "PROGRESS.md snippet must show the matched term: {:?}",
        progress_hit.snippet
    );
}
