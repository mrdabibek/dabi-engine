//! Local keyword retrieval over the repository for AI context: an
//! in-memory index built from `PROGRESS.md`,
//! `docs/adr/*.md`, `docs/research/*.md` (when that directory
//! exists), and symbol-ish lines of `crates/*/src/**/*.rs`.
//!
//! # How a host consumes this
//!
//! This module is an additive context source, not a rewiring of
//! [`AiRunner`](crate::AiRunner) or the provider network path. A
//! host builds a [`Retriever`] once for a repository root, calls
//! [`Retriever::retrieve`] (or
//! [`Retriever::context_for`]) for a query, and inserts the
//! result into the run it is about to start — most directly by
//! pushing [`RetrievalContext::to_chat_message`] (a system
//! [`ChatMessage`](crate::ChatMessage)) onto
//! [`AiRunRequest::messages`](crate::AiRunRequest::messages),
//! which is exactly the message list the provider request builder
//! serializes. A later slice may have the runner do that
//! insertion itself; nothing here owns or changes the
//! runner/provider request flow.
//!
//! # Index scope (honest limits)
//!
//! - Markdown contributes every line. Rust contributes only
//!   symbol-ish lines (lines whose first non-whitespace token
//!   starts a `pub` item, `fn`, `struct`, `enum`, `trait`,
//!   `impl`, `const`, `type`, or `mod` declaration), so bodies
//!   and comments in `.rs` files are snippet context only, never
//!   searchable text.
//! - Walking skips `target/` and `.git/` directories at any
//!   depth and skips binary file extensions (images, archives,
//!   libraries, media, and similar); unreadable or non-UTF-8
//!   files under the root are skipped, not fatal.
//! - The index is a snapshot taken in [`Retriever::build`]:
//!   files changed afterwards are invisible until the host
//!   rebuilds. There is no incremental update and no on-disk
//!   index format.
//!
//! # Tokenizer and scoring (`BM25`-lite)
//!
//! Text is tokenized into lowercase alphanumeric words: any
//! character that is not alphanumeric (whitespace, punctuation,
//! `_`, …) is a separator, so `run_with_approver` becomes the
//! three tokens `run`, `with`, `approver`. There is no stemming
//! and no synonym handling — matching is exact-token only.
//! Each indexed file is one document; its length `|D|` is its
//! token count over the indexed lines and `f(t, D)` is the
//! per-document term frequency. With `N` documents, `df(t)`
//! documents containing term `t`, and average document length
//! `avgdl`, the score of document `D` for query `Q` is the
//! `BM25` sum over the distinct query terms:
//!
//! ```text
//! score(D, Q) = Σ_{t ∈ Q} IDF(t) · f(t,D)·(k1+1) / (f(t,D) + k1·(1−b + b·|D|/avgdl))
//! IDF(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
//! k1 = 1.2, b = 0.75
//! ```
//!
//! One [`Hit`] is returned per scored document (the best
//! matching indexed line in that document, chosen by distinct
//! matched query terms, then total matched occurrences, then
//! earliest line), with the matched line ± 1 context line as
//! the snippet.
//!
//! # Determinism
//!
//! Identical inputs produce identical rankings: documents and
//! their terms are held in sorted (`BTreeMap`) order, the
//! query-term sum iterates in sorted order, and final hits are
//! sorted by descending score with ties broken by path, then
//! start line — no hash-map iteration order reaches the output.
//!
//! # Design limits (no embeddings)
//!
//! This is keyword retrieval only: **no embeddings**, no
//! semantic or vector search, no stemming, no stop-word list,
//! and no cross-file reasoning. A query whose exact tokens do
//! not occur in the index returns no hits. `std` only — no new
//! dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

use super::{ChatMessage, ChatRole};

/// Errors from building a [`Retriever`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RetrieveError {
    /// The root path passed to [`Retriever::build`] does not
    /// exist. Building over a missing root is an error (never a
    /// silently empty index) so a misconfigured host fails
    /// loudly instead of retrieving nothing.
    #[error("retrieval root does not exist: {path}")]
    MissingRoot {
        /// The missing root path, as supplied by the caller.
        path: PathBuf,
    },
    /// The root path exists but is not a directory.
    #[error("retrieval root is not a directory: {path}")]
    NotDirectory {
        /// The offending root path, as supplied by the caller.
        path: PathBuf,
    },
    /// The root directory itself could not be listed.
    #[error("failed to read retrieval root {path}: {message}")]
    Io {
        /// The root path that could not be read.
        path: PathBuf,
        /// Human-readable I/O error detail.
        message: String,
    },
}

/// One ranked retrieval result: a file, the 1-based inclusive
/// line range of its snippet (the best matching line ± 1
/// context line, clamped to the file), its `BM25`-lite score,
/// and the snippet text (the lines in that range joined with
/// `\n`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// File path (the root as supplied to [`Retriever::build`]
    /// joined with the file's location under it).
    pub path: PathBuf,
    /// 1-based first line of the snippet.
    pub start_line: usize,
    /// 1-based last line of the snippet (inclusive).
    pub end_line: usize,
    /// `BM25`-lite score; higher is more relevant.
    pub score: f64,
    /// Snippet text: lines `start_line..=end_line` joined by
    /// `\n` (no trailing newline).
    pub snippet: String,
}

/// Retrieved context ready to be included in a run: the query
/// that produced it and the ranked [`Hit`]s. This is the
/// additive hook a host (or a future runner revision) uses to
/// feed local retrieval into
/// [`AiRunRequest`](crate::AiRunRequest) without changing the
/// provider network path — see the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct RetrievalContext {
    /// The query these hits answer.
    pub query: String,
    /// Ranked hits, best first (empty when nothing matched).
    pub hits: Vec<Hit>,
}

impl RetrievalContext {
    /// A context from `query` and already-ranked `hits`.
    #[must_use]
    pub fn new(query: impl Into<String>, hits: Vec<Hit>) -> Self {
        Self {
            query: query.into(),
            hits,
        }
    }

    /// Whether no hit matched.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hits.is_empty()
    }

    /// Number of hits in this context.
    #[must_use]
    pub fn len(&self) -> usize {
        self.hits.len()
    }

    /// Plain-text rendering of the hits, suitable as the
    /// content of a system message: a header naming the query,
    /// then one `path:start-end` section per hit with its
    /// `BM25`-lite score and snippet. An empty context renders
    /// a single line saying nothing was retrieved, so a host
    /// can include it unconditionally or check
    /// [`Self::is_empty`] and skip it.
    #[must_use]
    pub fn render(&self) -> String {
        if self.hits.is_empty() {
            return format!("No local context retrieved for query {:?}.", self.query);
        }
        let mut out = format!("Retrieved local context for query {:?}:\n", self.query);
        for hit in &self.hits {
            // Writing into a `String` cannot fail.
            let _ = write!(
                out,
                "\n--- {}:{}-{} (score {:.6}) ---\n{}\n",
                hit.path.display(),
                hit.start_line,
                hit.end_line,
                hit.score,
                hit.snippet,
            );
        }
        out
    }

    /// This context as a system [`ChatMessage`] for
    /// [`AiRunRequest::messages`](crate::AiRunRequest::messages)
    /// — the list the provider request builder serializes into
    /// the request, which is where retrieved context reaches
    /// the model.
    #[must_use]
    pub fn to_chat_message(&self) -> ChatMessage {
        ChatMessage {
            role: ChatRole::System,
            content: self.render(),
        }
    }
}

/// In-memory keyword index over one repository root (see the
/// module docs for scope, scoring, and limits). Build with
/// [`Retriever::build`], query with [`Retriever::retrieve`].
#[derive(Clone, Debug)]
pub struct Retriever {
    root: PathBuf,
    documents: Vec<Document>,
    document_frequency: BTreeMap<String, usize>,
    average_length: f64,
}

/// Which part of a file is searchable text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileKind {
    /// Every line is indexed (`PROGRESS.md`, `docs/**/*.md`).
    Markdown,
    /// Only symbol-ish lines are indexed
    /// (`crates/*/src/**/*.rs`); other lines are snippet
    /// context only.
    RustSymbols,
}

/// One indexed file: original lines (for snippets), the
/// tokenized indexed lines, and per-document term frequencies.
#[derive(Clone, Debug)]
struct Document {
    path: PathBuf,
    lines: Vec<String>,
    targets: Vec<TargetLine>,
    term_frequencies: BTreeMap<String, usize>,
    length: usize,
}

/// One indexed line and its tokens. `line_index` is 0-based
/// into [`Document::lines`].
#[derive(Clone, Debug)]
struct TargetLine {
    line_index: usize,
    tokens: Vec<String>,
}

/// `BM25` saturation constant `k1` (see the module docs).
const BM25_K1: f64 = 1.2;
/// `BM25` length-normalization constant `b` (see the module
/// docs).
const BM25_B: f64 = 0.75;

/// Directory names never descended into while walking,
/// whatever the depth.
const SKIPPED_DIR_NAMES: [&str; 2] = ["target", ".git"];

/// File extensions treated as binary and never indexed, even
/// if a future scope change would otherwise include them.
const BINARY_EXTENSIONS: [&str; 26] = [
    "png", "jpg", "jpeg", "gif", "webp", "ico", "bmp", "pdf", "zip", "tar", "gz", "bz2", "xz",
    "7z", "exe", "dll", "so", "dylib", "o", "a", "rlib", "ttf", "otf", "woff", "woff2", "wasm",
];

impl Retriever {
    /// Build the index over `root` (see the module docs for
    /// exactly which files are indexed). Reads files now; the
    /// result is a snapshot until rebuilt.
    ///
    /// # Errors
    ///
    /// [`RetrieveError::MissingRoot`] when `root` does not
    /// exist, [`RetrieveError::NotDirectory`] when it exists
    /// but is not a directory, and [`RetrieveError::Io`] when
    /// the root itself cannot be listed. A root that exists but
    /// contains none of the indexed files builds an empty
    /// index (every query then returns no hits).
    pub fn build(root: impl AsRef<Path>) -> Result<Self, RetrieveError> {
        let root = root.as_ref().to_path_buf();
        if !root.exists() {
            return Err(RetrieveError::MissingRoot { path: root });
        }
        if !root.is_dir() {
            return Err(RetrieveError::NotDirectory { path: root });
        }
        // Probe the root listing once so an unreadable root is
        // an error rather than a silently empty index.
        fs::read_dir(&root).map_err(|error| RetrieveError::Io {
            path: root.clone(),
            message: error.to_string(),
        })?;

        let mut files: Vec<(PathBuf, FileKind)> = Vec::new();
        let progress = root.join("PROGRESS.md");
        if progress.is_file() {
            files.push((progress, FileKind::Markdown));
        }
        collect_markdown_dir(&root.join("docs").join("adr"), &mut files);
        collect_markdown_dir(&root.join("docs").join("research"), &mut files);
        collect_rust_sources(&root.join("crates"), &mut files);

        // Deterministic document order, independent of
        // filesystem enumeration order.
        files.sort_by(|a, b| a.0.cmp(&b.0));
        files.dedup();

        let mut documents: Vec<Document> = Vec::new();
        let mut document_frequency: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_length: usize = 0;
        for (path, kind) in &files {
            let Some(document) = load_document(path, *kind) else {
                continue;
            };
            total_length = total_length.saturating_add(document.length);
            for term in document.term_frequencies.keys() {
                *document_frequency.entry(term.clone()).or_insert(0) += 1;
            }
            documents.push(document);
        }
        let average_length = if documents.is_empty() {
            0.0
        } else {
            precision_f64(total_length) / precision_f64(documents.len())
        };

        Ok(Self {
            root,
            documents,
            document_frequency,
            average_length,
        })
    }

    /// The root this index was built over.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Number of indexed documents (files with at least one
    /// token in their indexed lines).
    #[must_use]
    pub fn document_count(&self) -> usize {
        self.documents.len()
    }

    /// Ranked hits for `query`, best first, at most `k` of
    /// them (one per document). An empty or tokenless query,
    /// `k == 0`, an empty index, or a query whose terms occur
    /// nowhere all return an empty vector — never an error and
    /// never a panic. Score ties break by path, then start
    /// line (see the module docs).
    #[must_use]
    pub fn retrieve(&self, query: &str, k: usize) -> Vec<Hit> {
        if k == 0 || self.documents.is_empty() || self.average_length <= 0.0 {
            return Vec::new();
        }
        // Distinct terms in sorted (`BTreeSet`) order: the
        // score sum below therefore runs in a fixed order.
        let query_terms: BTreeSet<String> = tokenize(query).into_iter().collect();
        if query_terms.is_empty() {
            return Vec::new();
        }

        let document_count = precision_f64(self.documents.len());
        let mut hits: Vec<Hit> = Vec::new();
        for document in &self.documents {
            let mut score = 0.0_f64;
            for term in &query_terms {
                let (Some(&df), Some(&tf)) = (
                    self.document_frequency.get(term),
                    document.term_frequencies.get(term),
                ) else {
                    continue;
                };
                // IDF(t) = ln(1 + (N − df + 0.5) / (df + 0.5))
                let df = precision_f64(df);
                let idf = (1.0 + (document_count - df + 0.5) / (df + 0.5)).ln();
                // tf component:
                // f·(k1+1) / (f + k1·(1−b + b·|D|/avgdl))
                let tf = precision_f64(tf);
                let length_norm =
                    1.0 - BM25_B + BM25_B * precision_f64(document.length) / self.average_length;
                let tf_factor = tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * length_norm);
                score += idf * tf_factor;
            }
            if score <= 0.0 || !score.is_finite() {
                continue;
            }
            let Some(best) = best_target_line(document, &query_terms) else {
                continue;
            };
            let start = best.line_index.saturating_sub(1);
            let end_exclusive = (best.line_index + 2).min(document.lines.len());
            hits.push(Hit {
                path: document.path.clone(),
                start_line: start + 1,
                end_line: end_exclusive,
                score,
                snippet: document.lines[start..end_exclusive].join("\n"),
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.start_line.cmp(&b.start_line))
                .then_with(|| a.end_line.cmp(&b.end_line))
        });
        hits.truncate(k);
        hits
    }

    /// [`Retriever::retrieve`] packaged with its query as the
    /// [`RetrievalContext`] a run can include (see the module
    /// docs for the consumption path).
    #[must_use]
    pub fn context_for(&self, query: &str, k: usize) -> RetrievalContext {
        RetrievalContext::new(query, self.retrieve(query, k))
    }
}

/// The indexed file of `path`, or `None` when the file cannot
/// be read as UTF-8 or contributes no tokens (empty files and
/// Rust files without any symbol-ish line are not documents).
fn load_document(path: &Path, kind: FileKind) -> Option<Document> {
    let content = fs::read_to_string(path).ok()?;
    let lines: Vec<String> = content.lines().map(ToOwned::to_owned).collect();

    let mut targets: Vec<TargetLine> = Vec::new();
    let mut term_frequencies: BTreeMap<String, usize> = BTreeMap::new();
    let mut length: usize = 0;
    for (line_index, line) in lines.iter().enumerate() {
        let indexed = match kind {
            FileKind::Markdown => true,
            FileKind::RustSymbols => is_symbol_line(line),
        };
        if !indexed {
            continue;
        }
        let tokens = tokenize(line);
        if tokens.is_empty() {
            continue;
        }
        length = length.saturating_add(tokens.len());
        for token in &tokens {
            *term_frequencies.entry(token.clone()).or_insert(0) += 1;
        }
        targets.push(TargetLine { line_index, tokens });
    }
    if length == 0 {
        return None;
    }

    Some(Document {
        path: path.to_path_buf(),
        lines,
        targets,
        term_frequencies,
        length,
    })
}

/// Whether a Rust source line is symbol-ish for indexing:
/// its first non-whitespace token starts a declaration
/// (`pub …`, `fn …`, `struct …`, `enum …`, `trait …`,
/// `impl …`, `const …`, `type …`, or `mod …`).
fn is_symbol_line(line: &str) -> bool {
    // `pub` alone covers `pub fn`/`pub struct`/… and
    // `pub(crate)` visibility spellings.
    const SYMBOL_PREFIXES: [&str; 9] = [
        "pub", "fn ", "struct ", "enum ", "trait ", "impl ", "const ", "type ", "mod ",
    ];
    let trimmed = line.trim_start();
    SYMBOL_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
}

/// Lowercase alphanumeric tokenization: maximal runs of
/// alphanumeric characters, lowercased; every other character
/// (including `_`) is a separator.
fn tokenize(text: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            current.extend(ch.to_lowercase());
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// The `[TargetLine]` of `document` whose tokens best match
/// `query_terms`: most distinct matched terms first, then
/// most total matched occurrences, then earliest line.
fn best_target_line<'a>(
    document: &'a Document,
    query_terms: &BTreeSet<String>,
) -> Option<&'a TargetLine> {
    let mut best: Option<(&TargetLine, usize, usize)> = None;
    for target in &document.targets {
        let mut distinct: BTreeSet<&str> = BTreeSet::new();
        let mut total: usize = 0;
        for token in &target.tokens {
            if query_terms.contains(token) {
                distinct.insert(token);
                total += 1;
            }
        }
        if distinct.is_empty() {
            continue;
        }
        let candidate = (target, distinct.len(), total);
        let replace = match best {
            None => true,
            Some((_, best_distinct, best_total)) => {
                candidate.1 > best_distinct
                    || (candidate.1 == best_distinct && candidate.2 > best_total)
            }
        };
        if replace {
            best = Some(candidate);
        }
    }
    best.map(|(target, _, _)| target)
}

/// Collect every `.md` file under `dir` (recursively) into
/// `out`. A missing directory contributes nothing — the
/// `docs/research` directory is optional.
fn collect_markdown_dir(dir: &Path, out: &mut Vec<(PathBuf, FileKind)>) {
    if dir.is_dir() {
        walk_dir(dir, "md", FileKind::Markdown, out);
    }
}

/// Collect every `.rs` file under `crates/<name>/src`
/// (recursively) for each crate directory under `crates_dir`.
fn collect_rust_sources(crates_dir: &Path, out: &mut Vec<(PathBuf, FileKind)>) {
    let Ok(entries) = fs::read_dir(crates_dir) else {
        return;
    };
    let mut crate_dirs: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let is_dir = entry.file_type().is_ok_and(|kind| kind.is_dir());
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if is_dir && !SKIPPED_DIR_NAMES.contains(&name.as_ref()) {
            crate_dirs.push(entry.path());
        }
    }
    crate_dirs.sort();
    for crate_dir in crate_dirs {
        let src = crate_dir.join("src");
        if src.is_dir() {
            walk_dir(&src, "rs", FileKind::RustSymbols, out);
        }
    }
}

/// Recursively collect files with extension `extension` under
/// `dir` into `out`, in sorted path order per directory.
/// Skips `target/` and `.git/` at any depth, symlinks (so a
/// link loop can never hang the walk), and binary extensions.
fn walk_dir(dir: &Path, extension: &str, kind: FileKind, out: &mut Vec<(PathBuf, FileKind)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<(PathBuf, bool)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        paths.push((entry.path(), file_type.is_dir()));
    }
    paths.sort_by(|a, b| a.0.cmp(&b.0));

    for (path, is_dir) in paths {
        if is_dir {
            let name = path
                .file_name()
                .map_or_default(|name| name.to_string_lossy().into_owned());
            if SKIPPED_DIR_NAMES.contains(&name.as_str()) {
                continue;
            }
            walk_dir(&path, extension, kind, out);
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext == extension)
            && !is_binary_path(&path)
        {
            out.push((path, kind));
        }
    }
}

/// Whether `path`'s extension names a binary format that must
/// never be tokenized as text.
fn is_binary_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            BINARY_EXTENSIONS
                .iter()
                .any(|binary| binary.eq_ignore_ascii_case(ext))
        })
}

/// `usize` → `f64` for scoring. Counts in any realistic index
/// are far below `2^53`, so the conversion is exact where it
/// matters and fully deterministic; the precision-loss lint
/// is acknowledged here in one place.
#[allow(clippy::cast_precision_loss)]
fn precision_f64(value: usize) -> f64 {
    value as f64
}
