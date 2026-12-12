//! Retrieval benchmark over a synthetic 200-document corpus, using only
//! the public `dabi_ai_protocol` API (`Retriever::build`, `retrieve`).
//!
//! Corpus layout follows the real index scope (see the `retrieval` module
//! docs): `PROGRESS.md`, `docs/adr/*.md`, `docs/research/*.md`, and
//! symbol-ish lines of `crates/*/src/**/*.rs` — 100 markdown documents and
//! 100 Rust files. Contents are generated deterministically with a simple
//! LCG (`std` only, no `rand` dependency).
//!
//! The corpus is built once per bench process into a leaked temp directory
//! (`std::env::temp_dir()/dabi_retrieval_bench_<pid>`): criterion repeats
//! bench bodies inside one process, so the corpus — and the query
//! `Retriever` — are created a single time via `OnceLock` and reused.
//! The directory is intentionally not deleted after the run (criterion's
//! generated `main` offers no end-of-run hook); a later bench process uses
//! a new pid, and a reused path is removed and recreated at startup. This
//! bench never touches real repository files.
//!
//! `index_build` measures `Retriever::build` per iteration against the
//! same corpus directory: the OS page cache makes repeat reads stable-ish,
//! so the number includes file IO against warm cache, not cold-disk IO.
//!
//! Run with e.g.
//! `cargo bench -p dabi_ai_protocol --bench retrieval -- --quick`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use criterion::{Criterion, criterion_group, criterion_main};
use dabi_ai_protocol::Retriever;

const MARKDOWN_ADR_COUNT: usize = 50;
const MARKDOWN_RESEARCH_COUNT: usize = 49;
const RUST_CRATE_COUNT: usize = 10;
const RUST_FILES_PER_CRATE: usize = 10;
const MARKDOWN_LINES: usize = 60;
const RUST_LINES: usize = 40;
const EXPECTED_DOCUMENTS: usize =
    1 + MARKDOWN_ADR_COUNT + MARKDOWN_RESEARCH_COUNT + RUST_CRATE_COUNT * RUST_FILES_PER_CRATE;

/// Vocabulary for the synthetic corpus. `wgpu`/`rollback`/`egui` and
/// `engine` are deliberately present so the common-term queries hit broadly;
/// `quixotic` is absent here and planted separately as the rare term.
const VOCAB: &[&str] = &[
    "engine",
    "rendering",
    "wgpu",
    "rollback",
    "egui",
    "ecs",
    "transform",
    "velocity",
    "snapshot",
    "delta",
    "window",
    "input",
    "physics",
    "audio",
    "scene",
    "asset",
    "editor",
    "benchmark",
    "criterion",
    "transport",
    "reliable",
    "packet",
    "session",
    "tick",
    "entity",
    "component",
    "system",
    "project",
    "build",
    "pipeline",
    "shader",
    "camera",
    "lighting",
    "material",
    "texture",
    "terrain",
    "spawn",
    "despawn",
    "archetype",
    "query",
    "storage",
    "dispatch",
    "worker",
    "thread",
    "cache",
    "index",
    "token",
    "document",
    "ledger",
    "progress",
    "verified",
    "blocked",
    "slice",
    "crate",
    "module",
    "function",
    "struct",
    "enum",
    "trait",
    "schema",
    "contract",
    "permission",
    "proposal",
    "runner",
    "provider",
];

/// Deterministic LCG (Knuth MMIX constants); `std`-only corpus randomness.
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    /// Uniform index in `0..len` (bias is irrelevant for a bench corpus).
    fn pick(&mut self, len: usize) -> usize {
        let len_u64 = u64::try_from(len).unwrap_or(1);
        usize::try_from(self.next_u64() % len_u64).unwrap_or(0)
    }

    fn word(&mut self) -> &'static str {
        VOCAB[self.pick(VOCAB.len())]
    }
}

/// One line of `count` space-joined vocabulary words.
fn words_line(lcg: &mut Lcg, count: usize) -> String {
    let mut line = String::new();
    for index in 0..count {
        if index > 0 {
            line.push(' ');
        }
        line.push_str(lcg.word());
    }
    line
}

/// A markdown document: a header plus `MARKDOWN_LINES` vocabulary lines.
fn markdown_document(lcg: &mut Lcg, title: &str) -> String {
    let mut content = format!("# {title}\n");
    for _ in 0..MARKDOWN_LINES {
        content.push_str(&words_line(lcg, 10));
        content.push('\n');
    }
    content
}

/// A Rust source file: a mix of symbol-ish lines (indexed) and body/comment
/// lines (snippet context only, never searchable), per the retriever scope.
fn rust_document(lcg: &mut Lcg, stem: &str) -> String {
    let mut content = String::new();
    for line_index in 0..RUST_LINES {
        let word = lcg.word();
        match line_index % 4 {
            0 => {
                let _ = writeln!(
                    content,
                    "pub fn bench_symbol_{stem}_{line_index}_{word}() {{}}"
                );
            }
            1 => {
                let _ = writeln!(
                    content,
                    "pub struct BenchHolder{line_index}{word} {{ field: u32 }}"
                );
            }
            2 => {
                let _ = writeln!(
                    content,
                    "pub const BENCH_CONST_{stem}_{line_index}: u32 = {line_index};"
                );
            }
            _ => {
                let _ = writeln!(
                    content,
                    "    // filler comment {stem} {} engine frame",
                    words_line(lcg, 6)
                );
            }
        }
    }
    content
}

/// Write `content` to `relative` under `root`, creating parents as needed.
fn write_file(root: &Path, relative: &str, content: &str) {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("bench corpus parent must be creatable");
    }
    fs::write(&path, content).expect("bench corpus file must be writable");
}

/// Build the synthetic corpus under `root` (see the module docs for layout).
/// The rare term `quixotic` is planted in exactly one markdown document and
/// one Rust symbol line so the rare-term query has document frequency 2.
fn create_corpus(root: &Path) {
    let mut lcg = Lcg::new(0xDA81_0001_2026);

    write_file(
        root,
        "PROGRESS.md",
        &markdown_document(&mut lcg, "Progress"),
    );

    for index in 0..MARKDOWN_ADR_COUNT {
        let title = format!("ADR bench document {index}");
        let mut content = markdown_document(&mut lcg, &title);
        if index == 0 {
            content.push_str("quixotic benchneedle rareterm appears only in this document\n");
        }
        write_file(root, &format!("docs/adr/adr-{index:03}.md"), &content);
    }
    for index in 0..MARKDOWN_RESEARCH_COUNT {
        let title = format!("Research bench document {index}");
        let content = markdown_document(&mut lcg, &title);
        write_file(
            root,
            &format!("docs/research/research-{index:03}.md"),
            &content,
        );
    }
    for crate_index in 0..RUST_CRATE_COUNT {
        for file_index in 0..RUST_FILES_PER_CRATE {
            let stem = format!("c{crate_index:02}m{file_index:02}");
            let mut content = rust_document(&mut lcg, &stem);
            if crate_index == 0 && file_index == 0 {
                content.push_str("pub fn quixotic_builder() {}\n");
            }
            write_file(
                root,
                &format!("crates/bench_crate_{crate_index:02}/src/module_{file_index:02}.rs"),
                &content,
            );
        }
    }
}

/// Corpus root, created once per bench process (see the module docs).
fn corpus_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        let root =
            std::env::temp_dir().join(format!("dabi_retrieval_bench_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("bench corpus root must be creatable");
        create_corpus(&root);
        root
    })
    .as_path()
}

/// Query index over the corpus, built once per bench process.
fn query_retriever() -> &'static Retriever {
    static RETRIEVER: OnceLock<Retriever> = OnceLock::new();
    RETRIEVER
        .get_or_init(|| Retriever::build(corpus_root()).expect("bench corpus must build an index"))
}

fn bench_retrieval(criterion: &mut Criterion) {
    let root = corpus_root();
    let retriever = query_retriever();

    // Sanity outside the timed region: the corpus built as designed and
    // each query class behaves as labelled before it is timed.
    assert_eq!(
        retriever.document_count(),
        EXPECTED_DOCUMENTS,
        "synthetic corpus must yield exactly the designed document count"
    );
    assert!(
        !retriever.retrieve("wgpu rollback egui", 10).is_empty(),
        "common-term query must hit the synthetic corpus"
    );
    assert!(
        !retriever.retrieve("quixotic", 10).is_empty(),
        "rare-term query must hit the two planted documents"
    );
    assert!(
        retriever.retrieve("zzzznopeabsent", 10).is_empty(),
        "absent-term query must hit nothing"
    );

    let mut group = criterion.benchmark_group("retrieval");

    // Full index build per iteration against the same corpus directory
    // (warm page cache; includes file IO — see the module docs).
    group.bench_function("index_build_200_files", |bencher| {
        bencher.iter(|| {
            std::hint::black_box(
                Retriever::build(std::hint::black_box(root)).expect("bench index build"),
            )
        });
    });

    group.bench_function("query_common_term", |bencher| {
        bencher.iter(|| std::hint::black_box(retriever.retrieve("wgpu rollback egui", 10)));
    });

    group.bench_function("query_rare_term", |bencher| {
        bencher.iter(|| std::hint::black_box(retriever.retrieve("quixotic", 10)));
    });

    group.bench_function("query_absent_term", |bencher| {
        bencher.iter(|| std::hint::black_box(retriever.retrieve("zzzznopeabsent", 10)));
    });

    group.finish();
}

criterion_group!(benches, bench_retrieval);
criterion_main!(benches);
