//! Dabi Engine virtual filesystem (Tier 1): contained relative paths over
//! filesystem and in-memory backends.
//!
//! Master spec §4 lists `dabi_vfs` as the Tier-1 path abstraction. This
//! slice delivers the containment model plus two backends:
//!
//! - [`VfsPath`]: a normalized, relative, slash-separated path inside a
//!   virtual root. Construction rejects absolute paths, drive-letter
//!   prefixes (e.g. `C:`), backslashes, NUL bytes, and `..` traversal
//!   (never silently clamped); `.` components are dropped and repeated or
//!   trailing slashes collapse. The empty path is the root.
//! - [`FsVfs`]: a canonicalized host directory mount. Resolution rejects
//!   any symbolic-link component under the root (both escaping and
//!   contained symlinks) and offers [`FsVfs::resolve_host`] for callers
//!   that receive host-style job paths (relative to the root, or absolute
//!   only if lexically inside the canonical root).
//! - [`MemVfs`]: an in-memory `BTreeMap` of files with the same path
//!   semantics and [`Vfs`] contract, for tests, scripts, and future
//!   wasm/non-filesystem use.
//!
//! Both backends implement the object-safe [`Vfs`] trait (`read`,
//! `read_to_string`, `write_atomic`, `exists`, `is_file`, `is_dir`,
//! `remove_file`, `metadata_len`, `list_dir`, `walk_files`).
//! `write_atomic` writes a unique sibling temp file, `sync_all`s it, and
//! renames it over the destination (mirroring the repo's atomic-save
//! pattern); listeners never observe a half-written file at the target
//! path. `walk_files` lists regular files recursively in sorted order,
//! skipping directory entries named `target` and `.git` at any depth and
//! filtering by extension case-insensitively (empty filter = all files).
//!
//! # Security rules (v1)
//!
//! - **Path model.** [`VfsPath`] values are always relative and
//!   normalized; they cannot name a parent, an absolute path, a drive
//!   prefix, a backslash (so `\` is rejected on every platform rather
//!   than treated as a separator), or a NUL byte. Rejection is explicit
//!   ([`VfsError::InvalidPath`]); there is no lexical clamping of `..`.
//! - **Root canonicalization.** [`FsVfs::new`] requires an existing
//!   directory and stores its canonical path, so symlinks in the mount
//!   prefix itself (e.g. a symlinked temp root) are resolved once at
//!   construction.
//! - **Symlink policy.** Any symlink component *under* the root — final
//!   component or intermediate, escaping or contained — is rejected with
//!   [`VfsError::SymlinkNotAllowed`]. Symlinks are never followed. This
//!   is deterministic and avoids following a link whose target might lie
//!   outside the root; [`Vfs`] `list_dir`/`walk_files` skip symlink
//!   entries.
//! - **Host paths.** [`FsVfs::resolve_host`] interprets a relative host
//!   path lexically relative to the root (not the process cwd), and an
//!   absolute path only when it lies lexically under the canonical root
//!   (no host `canonicalize`, so symlink aliases of the root are
//!   rejected as [`VfsError::OutsideRoot`]). The resulting relative path
//!   goes through the same symlink-rejecting resolution.
//! - **TOCTOU caveat.** Resolution checks each component with
//!   `symlink_metadata` before the operation runs, but the check and the
//!   subsequent I/O are separate syscalls. A concurrent actor able to
//!   mutate the tree can race between them. The v1 trust model is a
//!   local single-user process; for hostile concurrent mutation, run the
//!   process inside an OS sandbox or private mount namespace.
//! - **Non-goals (v1).** No async I/O, memory mapping, change watching,
//!   archive/zip mounting, quota/case-folding layer, or `serde`
//!   integration (paths serialize as their normalized string if a caller
//!   needs that). [`MemVfs`] has no explicit empty-directory entries: a
//!   directory exists while some file exists beneath it.
//!
//! # Example
//!
//! ```
//! use dabi_vfs::{MemVfs, Vfs, VfsError, VfsPath};
//!
//! let vfs = MemVfs::new();
//! let path = VfsPath::parse("scenes/level.dabiscene").expect("valid relative path");
//! vfs.write_atomic(&path, b"scene bytes").expect("atomic write");
//! assert_eq!(vfs.read(&path).expect("read back"), b"scene bytes");
//! assert_eq!(vfs.metadata_len(&path).expect("length"), 11);
//! assert!(vfs.exists(&path));
//! assert_eq!(
//!     VfsPath::parse("../escape").expect_err("traversal rejected"),
//!     VfsError::InvalidPath {
//!         path: "../escape".to_owned(),
//!         reason: "parent traversal component \"..\" is not allowed".to_owned(),
//!     }
//! );
//! ```

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Directory names skipped by [`Vfs::walk_files`] at any depth.
const SKIP_DIRS: [&str; 2] = ["target", ".git"];

/// Counter for unique sibling temp names used by [`FsVfs`] atomic writes.
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A normalized, relative virtual path within a mounted root.
///
/// The canonical string form is slash-separated with no leading slash, no
/// trailing slash, no `.` components, and no repeated slashes; the root
/// is the empty string. `Display` prints this canonical form and
/// `FromStr` parses with the same rules as [`VfsPath::parse`].
///
/// Construction rejects absolute paths (leading `/`), drive-letter
/// prefixes (`X:` at the start), backslashes anywhere (rejected even on
/// platforms that treat `\` as a separator, so virtual paths are
/// portable), NUL bytes, and `..` components. `.` components are
/// normalized away, and repeated or trailing slashes are collapsed; the
/// empty string and `.` both denote the root.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VfsPath(String);

impl VfsPath {
    /// Parses and normalizes a virtual path string.
    ///
    /// See the [`VfsPath`] type docs for the exact normalization and
    /// rejection rules.
    pub fn parse(raw: &str) -> Result<Self, VfsError> {
        let invalid = |reason: &str| VfsError::InvalidPath {
            path: raw.to_owned(),
            reason: reason.to_owned(),
        };
        if raw.as_bytes().contains(&0) {
            return Err(invalid("NUL byte is not allowed"));
        }
        if raw.contains('\\') {
            return Err(invalid(
                "backslash is not allowed; use '/' as the path separator",
            ));
        }
        if raw.starts_with('/') {
            return Err(invalid(
                "absolute path is not allowed; paths are relative to the virtual root",
            ));
        }
        if is_drive_prefixed(raw) {
            return Err(invalid(
                "drive-letter prefix is not allowed in a virtual path",
            ));
        }
        let mut normalized: Vec<&str> = Vec::new();
        for component in raw.split('/') {
            match component {
                "" | "." => {}
                ".." => {
                    return Err(invalid("parent traversal component \"..\" is not allowed"));
                }
                other => normalized.push(other),
            }
        }
        Ok(Self(normalized.join("/")))
    }

    /// Returns the root path (the empty relative path).
    pub fn root() -> Self {
        Self(String::new())
    }

    /// Returns `true` when this path is the virtual root.
    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the canonical slash-separated relative path string (empty
    /// for the root).
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Iterates over the non-empty path components in order.
    pub fn components(&self) -> impl Iterator<Item = &str> {
        self.0.split('/').filter(|component| !component.is_empty())
    }

    /// Returns the parent path, or `None` for the root itself. A
    /// top-level component's parent is the root path.
    pub fn parent(&self) -> Option<Self> {
        if self.is_root() {
            None
        } else {
            match self.0.rsplit_once('/') {
                Some((parent, _)) => Some(Self(parent.to_owned())),
                None => Some(Self::root()),
            }
        }
    }
}

/// Returns `true` if `raw` starts with an ASCII-letter drive prefix such
/// as `C:` (the backslash form is already rejected before this check).
fn is_drive_prefixed(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

impl fmt::Display for VfsPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for VfsPath {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl FromStr for VfsPath {
    type Err = VfsError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse(raw)
    }
}

/// Errors from virtual path parsing, root validation, and backend
/// operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VfsError {
    /// A virtual path string violated the [`VfsPath`] rules. `reason`
    /// names the offending component for traversal (`..`) and
    /// drive-prefix rejections.
    #[error("invalid virtual path {path:?}: {reason}")]
    InvalidPath {
        /// The original input string, unchanged.
        path: String,
        /// Human-readable explanation of the rejection.
        reason: String,
    },
    /// A mount root could not be canonicalized (missing or unreadable) or
    /// is not a directory.
    #[error("invalid virtual root {path:?}: {reason}")]
    InvalidRoot {
        /// Root path as supplied by the caller.
        path: PathBuf,
        /// Underlying error text or `not a directory`.
        reason: String,
    },
    /// The requested path does not exist in the backend.
    #[error("path not found: {0}")]
    NotFound(VfsPath),
    /// A host path does not lie inside the virtual root.
    #[error("path outside root: {0}")]
    OutsideRoot(String),
    /// A path component under the root is a symbolic link. Symlinks are
    /// never followed, whether they point inside or outside the root.
    #[error("symlink component is not allowed in path: {0}")]
    SymlinkNotAllowed(VfsPath),
    /// A path component that must be a directory is not one.
    #[error("not a directory: {0}")]
    NotADirectory(VfsPath),
    /// The operation requires a regular file but the path is a directory
    /// (including the root).
    #[error("is a directory: {0}")]
    IsADirectory(VfsPath),
    /// Underlying filesystem I/O failed, or file contents were not valid
    /// UTF-8 when read as a string.
    #[error("io error: {0}")]
    Io(String),
}

/// Kind of an entry returned by [`Vfs::list_dir`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EntryKind {
    /// Regular file.
    File,
    /// Directory.
    Dir,
}

/// One sorted child entry returned by [`Vfs::list_dir`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    /// Child name (a single path component, no `/`).
    pub name: String,
    /// File or directory kind; symlinks and special files are skipped.
    pub kind: EntryKind,
}

/// Object-safe abstraction shared by [`FsVfs`] and [`MemVfs`].
///
/// All methods take an already-normalized [`VfsPath`]; path syntax errors
/// surface earlier at [`VfsPath::parse`]. Missing paths map to
/// [`VfsError::NotFound`] where an error is returned; the boolean
/// predicates (`exists`, `is_file`, `is_dir`) return `false` for missing
/// paths, symlinks, and other non-matching kinds.
pub trait Vfs {
    /// Reads the full contents of the regular file at `path`.
    fn read(&self, path: &VfsPath) -> Result<Vec<u8>, VfsError>;

    /// Reads the file at `path` as UTF-8 text. Invalid UTF-8 content is
    /// reported as [`VfsError::Io`].
    fn read_to_string(&self, path: &VfsPath) -> Result<String, VfsError> {
        let bytes = self.read(path)?;
        String::from_utf8(bytes)
            .map_err(|error| VfsError::Io(format!("invalid UTF-8 in {path}: {error}")))
    }

    /// Atomically writes `bytes` to `path`: creates missing parent
    /// directories inside the root, writes and syncs a unique sibling
    /// temporary file, then renames it over the destination. Writing over
    /// an existing directory fails with [`VfsError::IsADirectory`]; an
    /// existing regular file is replaced.
    fn write_atomic(&self, path: &VfsPath, bytes: &[u8]) -> Result<(), VfsError>;

    /// Returns `true` if `path` names an existing file or directory in
    /// the backend (the root always exists).
    fn exists(&self, path: &VfsPath) -> bool;

    /// Returns `true` if `path` names an existing regular file.
    fn is_file(&self, path: &VfsPath) -> bool;

    /// Returns `true` if `path` names an existing directory (including
    /// the root).
    fn is_dir(&self, path: &VfsPath) -> bool;

    /// Removes the regular file at `path`. Missing paths fail with
    /// [`VfsError::NotFound`]; directories fail with
    /// [`VfsError::IsADirectory`].
    fn remove_file(&self, path: &VfsPath) -> Result<(), VfsError>;

    /// Returns the byte length of the regular file at `path`.
    fn metadata_len(&self, path: &VfsPath) -> Result<u64, VfsError>;

    /// Lists the immediate children of the directory at `path`, sorted by
    /// name ascending. Symlinks and special files are skipped, as are
    /// non-UTF-8 names on filesystem mounts (which cannot be represented
    /// as [`VfsPath`] components). A missing path is
    /// [`VfsError::NotFound`]; a regular file is
    /// [`VfsError::NotADirectory`].
    fn list_dir(&self, path: &VfsPath) -> Result<Vec<DirEntry>, VfsError>;

    /// Recursively lists regular files under the root, sorted by
    /// [`VfsPath`] order. Directories named `target` or `.git` (any
    /// depth) and symlink entries are skipped. When `extensions` is
    /// non-empty, only files whose lowercased extension matches one of
    /// the given extensions (case-insensitive, leading `.` tolerated) are
    /// returned; an empty slice returns every regular file.
    fn walk_files(&self, extensions: &[&str]) -> Result<Vec<VfsPath>, VfsError>;
}

/// Normalizes extension filters: strips one leading `.`, lowercases.
fn normalize_extensions(extensions: &[&str]) -> Vec<String> {
    extensions
        .iter()
        .map(|extension| {
            extension
                .strip_prefix('.')
                .unwrap_or(extension)
                .to_ascii_lowercase()
        })
        .collect()
}

/// Returns `true` if `path` matches the normalized extension filter
/// (empty filter matches every regular file).
fn matches_extension(path: &VfsPath, normalized_extensions: &[String]) -> bool {
    if normalized_extensions.is_empty() {
        return true;
    }
    Path::new(path.as_str())
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            let lowered = extension.to_ascii_lowercase();
            normalized_extensions.contains(&lowered)
        })
}

/// Joins a single child name from `list_dir` onto its parent path.
fn join_child(parent: &VfsPath, name: &str) -> VfsPath {
    if parent.is_root() {
        VfsPath(name.to_owned())
    } else {
        VfsPath(format!("{}/{name}", parent.as_str()))
    }
}

/// Maps a host-style `relative` path into [`VfsPath`] without consulting
/// the host filesystem or process cwd: `.` is ignored, `..` traversals
/// are rejected, and non-UTF-8 components are rejected.
fn host_relative_to_vfs(relative: &Path, original: &Path) -> Result<VfsPath, VfsError> {
    let mut parts: Vec<&str> = Vec::new();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => match part.to_str() {
                Some(text) => parts.push(text),
                None => {
                    return Err(VfsError::InvalidPath {
                        path: original.display().to_string(),
                        reason: "non-UTF-8 path component is not allowed".to_owned(),
                    });
                }
            },
            Component::ParentDir => {
                return Err(VfsError::InvalidPath {
                    path: original.display().to_string(),
                    reason: "parent traversal component \"..\" is not allowed".to_owned(),
                });
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(VfsError::InvalidPath {
                    path: original.display().to_string(),
                    reason: "absolute or prefixed path is not allowed here".to_owned(),
                });
            }
        }
    }
    VfsPath::parse(&parts.join("/"))
}

/// Filesystem-backed virtual filesystem rooted at a canonicalized host
/// directory.
///
/// Construction requires an existing directory; the root is canonicalized
/// once so symlinks in the mount prefix are resolved at mount time. Any
/// symlink component under the canonical root is rejected at resolution
/// time (see the crate docs for the security model and TOCTOU caveat).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsVfs {
    root: PathBuf,
}

impl FsVfs {
    /// Mounts an existing host directory as a virtual root.
    ///
    /// The directory must exist and be a directory; the stored root is
    /// its canonical path. Missing/unreadable paths and non-directories
    /// return [`VfsError::InvalidRoot`].
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, VfsError> {
        let given = root.into();
        let canonical = fs::canonicalize(&given).map_err(|error| VfsError::InvalidRoot {
            path: given.clone(),
            reason: error.to_string(),
        })?;
        let metadata = fs::metadata(&canonical).map_err(|error| VfsError::InvalidRoot {
            path: given.clone(),
            reason: error.to_string(),
        })?;
        if !metadata.is_dir() {
            return Err(VfsError::InvalidRoot {
                path: given,
                reason: "not a directory".to_owned(),
            });
        }
        Ok(Self { root: canonical })
    }

    /// Returns the canonical root directory path.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves a virtual path to a host path inside the root, enforcing
    /// containment: every existing component under the root is inspected
    /// with `symlink_metadata`; a symlink component fails with
    /// [`VfsError::SymlinkNotAllowed`], and a non-directory intermediate
    /// component fails with [`VfsError::NotADirectory`]. Missing leaf
    /// components are allowed (callers that write create them inside the
    /// root). Paths are not required to exist.
    pub fn resolve(&self, path: &VfsPath) -> Result<PathBuf, VfsError> {
        let mut current = self.root.clone();
        let mut prefix = String::new();
        let mut components = path.components().peekable();
        while let Some(component) = components.next() {
            current.push(component);
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(component);
            match fs::symlink_metadata(&current) {
                Ok(metadata) => {
                    if metadata.file_type().is_symlink() {
                        return Err(VfsError::SymlinkNotAllowed(path.clone()));
                    }
                    if components.peek().is_some() && !metadata.is_dir() {
                        return Err(VfsError::NotADirectory(VfsPath(prefix)));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    // Everything below a missing component is missing too;
                    // append the remaining components lexically.
                    for rest in components {
                        current.push(rest);
                    }
                    return Ok(current);
                }
                Err(error) => {
                    return Err(VfsError::Io(format!(
                        "cannot inspect {}: {error}",
                        current.display()
                    )));
                }
            }
        }
        Ok(current)
    }

    /// Resolves a host-style job path with containment.
    ///
    /// Relative paths are interpreted lexically relative to the root
    /// (never the process cwd) and then passed through
    /// [`FsVfs::resolve`]. Absolute paths are accepted only when they lie
    /// lexically under the canonical root; an absolute path outside the
    /// root fails with [`VfsError::OutsideRoot`]. Traversal components are
    /// rejected with [`VfsError::InvalidPath`] (never clamped), and the
    /// resulting virtual path still goes through symlink-rejecting
    /// resolution. Host path aliases of the root that rely on a symlink
    /// are not canonicalized and therefore count as outside the root.
    pub fn resolve_host(&self, host: &Path) -> Result<PathBuf, VfsError> {
        let relative = if host.is_absolute() {
            host.strip_prefix(&self.root)
                .map_err(|_| VfsError::OutsideRoot(host.display().to_string()))?
        } else {
            host
        };
        let virtual_path = host_relative_to_vfs(relative, host)?;
        self.resolve(&virtual_path)
    }
}

/// Maps an I/O error from an operation on `path` to a typed [`VfsError`],
/// recovering the path from the error kind where the OS provides it.
fn map_fs_io(path: &VfsPath, resolved: &Path, error: &io::Error) -> VfsError {
    let kind = error.kind();
    match kind {
        io::ErrorKind::NotFound => VfsError::NotFound(path.clone()),
        io::ErrorKind::IsADirectory => VfsError::IsADirectory(path.clone()),
        io::ErrorKind::NotADirectory => VfsError::NotADirectory(path.clone()),
        _ => VfsError::Io(format!("{}: {error}", resolved.display())),
    }
}

impl Vfs for FsVfs {
    fn read(&self, path: &VfsPath) -> Result<Vec<u8>, VfsError> {
        let resolved = self.resolve(path)?;
        fs::read(&resolved).map_err(|error| map_fs_io(path, &resolved, &error))
    }

    fn write_atomic(&self, path: &VfsPath, bytes: &[u8]) -> Result<(), VfsError> {
        if path.is_root() {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        let resolved = self.resolve(path)?;
        match fs::symlink_metadata(&resolved) {
            Ok(metadata) if metadata.is_dir() => return Err(VfsError::IsADirectory(path.clone())),
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(map_fs_io(path, &resolved, &error)),
        }
        if let Some(parent) = resolved.parent() {
            fs::create_dir_all(parent).map_err(|error| map_fs_io(path, &resolved, &error))?;
        }

        // Unique sibling temp file (same directory/filesystem as the
        // destination) so the final rename is atomic on POSIX.
        let mut tmp_path = PathBuf::new();
        let mut created = None;
        let mut last_error = None;
        for _ in 0..64 {
            let counter = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let mut tmp_name = resolved.as_os_str().to_owned();
            tmp_name.push(format!(".tmp.{}.{counter}", std::process::id()));
            tmp_path = PathBuf::from(tmp_name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(file) => {
                    created = Some(file);
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    last_error = Some(error);
                }
                Err(error) => return Err(map_fs_io(path, &tmp_path, &error)),
            }
        }
        let Some(mut file) = created else {
            return Err(VfsError::Io(format!(
                "cannot create temporary file beside {}: {}",
                resolved.display(),
                last_error.map_or_else(|| "name collision".to_owned(), |error| error.to_string())
            )));
        };

        let write_result = (|| -> io::Result<()> {
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(map_fs_io(path, &resolved, &error));
        }
        if let Err(error) = fs::rename(&tmp_path, &resolved) {
            let _ = fs::remove_file(&tmp_path);
            return Err(map_fs_io(path, &resolved, &error));
        }
        Ok(())
    }

    fn exists(&self, path: &VfsPath) -> bool {
        self.resolve(path).is_ok_and(|resolved| {
            fs::symlink_metadata(&resolved)
                .is_ok_and(|metadata| metadata.is_file() || metadata.is_dir())
        })
    }

    fn is_file(&self, path: &VfsPath) -> bool {
        !path.is_root()
            && self.resolve(path).is_ok_and(|resolved| {
                fs::symlink_metadata(&resolved).is_ok_and(|metadata| metadata.is_file())
            })
    }

    fn is_dir(&self, path: &VfsPath) -> bool {
        self.resolve(path).is_ok_and(|resolved| {
            fs::symlink_metadata(&resolved).is_ok_and(|metadata| metadata.is_dir())
        })
    }

    fn remove_file(&self, path: &VfsPath) -> Result<(), VfsError> {
        let resolved = self.resolve(path)?;
        match fs::symlink_metadata(&resolved) {
            Ok(metadata) if metadata.is_dir() => return Err(VfsError::IsADirectory(path.clone())),
            Ok(_) => {}
            Err(error) => return Err(map_fs_io(path, &resolved, &error)),
        }
        fs::remove_file(&resolved).map_err(|error| map_fs_io(path, &resolved, &error))
    }

    fn metadata_len(&self, path: &VfsPath) -> Result<u64, VfsError> {
        let resolved = self.resolve(path)?;
        let metadata =
            fs::symlink_metadata(&resolved).map_err(|error| map_fs_io(path, &resolved, &error))?;
        if metadata.is_dir() {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        Ok(metadata.len())
    }

    fn list_dir(&self, path: &VfsPath) -> Result<Vec<DirEntry>, VfsError> {
        let resolved = self.resolve(path)?;
        let metadata =
            fs::symlink_metadata(&resolved).map_err(|error| map_fs_io(path, &resolved, &error))?;
        if !metadata.is_dir() {
            return Err(VfsError::NotADirectory(path.clone()));
        }
        let mut entries = Vec::new();
        let read_dir =
            fs::read_dir(&resolved).map_err(|error| map_fs_io(path, &resolved, &error))?;
        for entry in read_dir {
            let entry =
                entry.map_err(|error| VfsError::Io(format!("{}: {error}", resolved.display())))?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let child_path = entry.path();
            let child_meta = match fs::symlink_metadata(&child_path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => {
                    return Err(VfsError::Io(format!("{}: {error}", child_path.display())));
                }
            };
            let file_type = child_meta.file_type();
            if file_type.is_symlink() || !(file_type.is_file() || file_type.is_dir()) {
                continue;
            }
            let kind = if file_type.is_dir() {
                EntryKind::Dir
            } else {
                EntryKind::File
            };
            entries.push(DirEntry {
                name: name.to_owned(),
                kind,
            });
        }
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(entries)
    }

    fn walk_files(&self, extensions: &[&str]) -> Result<Vec<VfsPath>, VfsError> {
        let normalized = normalize_extensions(extensions);
        let mut files = Vec::new();
        walk_fs_dir(self, &VfsPath::root(), &normalized, &mut files)?;
        files.sort();
        Ok(files)
    }
}

/// Recursive filesystem walk helper for [`FsVfs::walk_files`].
fn walk_fs_dir(
    vfs: &FsVfs,
    dir: &VfsPath,
    normalized_extensions: &[String],
    files: &mut Vec<VfsPath>,
) -> Result<(), VfsError> {
    for entry in vfs.list_dir(dir)? {
        let child = join_child(dir, &entry.name);
        match entry.kind {
            EntryKind::File => {
                if matches_extension(&child, normalized_extensions) {
                    files.push(child);
                }
            }
            EntryKind::Dir => {
                if SKIP_DIRS.contains(&entry.name.as_str()) {
                    continue;
                }
                walk_fs_dir(vfs, &child, normalized_extensions, files)?;
            }
        }
    }
    Ok(())
}

/// In-memory virtual filesystem backed by a `BTreeMap` of flat file
/// paths.
///
/// Implements the same [`Vfs`] contract as [`FsVfs`] for tests, scripts,
/// and non-filesystem uses. Directories are implicit: `a` is a directory
/// while some file exists under `a/...`, and there is no representation
/// of an empty directory. There are no symlinks in this backend.
#[derive(Debug)]
pub struct MemVfs {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl Default for MemVfs {
    fn default() -> Self {
        Self::new()
    }
}

impl MemVfs {
    /// Creates an empty in-memory filesystem (only the root exists).
    pub fn new() -> Self {
        Self {
            files: Mutex::new(BTreeMap::new()),
        }
    }

    /// Locks the file map, recovering the inner guard if a previous
    /// holder panicked (the map is plain data, so recovery is safe).
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Vec<u8>>> {
        self.files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Returns `true` if `path` is an implicit directory in `map` (some file
/// exists beneath it, or it is the root).
fn mem_is_dir(map: &BTreeMap<String, Vec<u8>>, path: &str) -> bool {
    if path.is_empty() {
        return true;
    }
    let prefix = format!("{path}/");
    map.keys().any(|key| key.starts_with(&prefix))
}

/// Returns the first proper ancestor of `path` that exists as a file, if
/// any: writing or descending through it is invalid.
fn mem_ancestor_file(map: &BTreeMap<String, Vec<u8>>, path: &str) -> Option<VfsPath> {
    let mut prefix = String::new();
    for component in path.split('/') {
        if component.is_empty() {
            continue;
        }
        if !prefix.is_empty() {
            let ancestor = map.contains_key(&prefix);
            if ancestor {
                return Some(VfsPath(prefix));
            }
            prefix.push('/');
        }
        prefix.push_str(component);
    }
    None
}

/// Error for a missing `path` in `map`: if a proper ancestor exists as a
/// file the path is invalid ([`VfsError::NotADirectory`]); otherwise it
/// is simply absent ([`VfsError::NotFound`]).
fn mem_missing_error(map: &BTreeMap<String, Vec<u8>>, path: &VfsPath) -> VfsError {
    match mem_ancestor_file(map, path.as_str()) {
        Some(ancestor) => VfsError::NotADirectory(ancestor),
        None => VfsError::NotFound(path.clone()),
    }
}

impl Vfs for MemVfs {
    fn read(&self, path: &VfsPath) -> Result<Vec<u8>, VfsError> {
        let map = self.lock();
        if let Some(bytes) = map.get(path.as_str()) {
            return Ok(bytes.clone());
        }
        if mem_is_dir(&map, path.as_str()) {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        Err(mem_missing_error(&map, path))
    }

    fn write_atomic(&self, path: &VfsPath, bytes: &[u8]) -> Result<(), VfsError> {
        if path.is_root() {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        let mut map = self.lock();
        if mem_is_dir(&map, path.as_str()) {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        if let Some(ancestor) = mem_ancestor_file(&map, path.as_str()) {
            return Err(VfsError::NotADirectory(ancestor));
        }
        map.insert(path.as_str().to_owned(), bytes.to_vec());
        Ok(())
    }

    fn exists(&self, path: &VfsPath) -> bool {
        let map = self.lock();
        if path.is_root() {
            return true;
        }
        map.contains_key(path.as_str()) || mem_is_dir(&map, path.as_str())
    }

    fn is_file(&self, path: &VfsPath) -> bool {
        !path.is_root() && self.lock().contains_key(path.as_str())
    }

    fn is_dir(&self, path: &VfsPath) -> bool {
        mem_is_dir(&self.lock(), path.as_str())
    }

    fn remove_file(&self, path: &VfsPath) -> Result<(), VfsError> {
        let mut map = self.lock();
        if map.remove(path.as_str()).is_some() {
            return Ok(());
        }
        if mem_is_dir(&map, path.as_str()) {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        Err(mem_missing_error(&map, path))
    }

    fn metadata_len(&self, path: &VfsPath) -> Result<u64, VfsError> {
        let map = self.lock();
        if let Some(bytes) = map.get(path.as_str()) {
            return Ok(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        }
        if mem_is_dir(&map, path.as_str()) {
            return Err(VfsError::IsADirectory(path.clone()));
        }
        Err(mem_missing_error(&map, path))
    }

    fn list_dir(&self, path: &VfsPath) -> Result<Vec<DirEntry>, VfsError> {
        let map = self.lock();
        if map.contains_key(path.as_str()) {
            return Err(VfsError::NotADirectory(path.clone()));
        }
        let prefix = if path.is_root() {
            String::new()
        } else {
            format!("{}/", path.as_str())
        };
        if !path.is_root() && !mem_is_dir(&map, path.as_str()) {
            return Err(mem_missing_error(&map, path));
        }
        let mut children: BTreeMap<String, EntryKind> = BTreeMap::new();
        for key in map.keys() {
            let Some(rest) = key.strip_prefix(&prefix) else {
                continue;
            };
            if rest.is_empty() {
                continue;
            }
            if let Some((first, _)) = rest.split_once('/') {
                children.insert(first.to_owned(), EntryKind::Dir);
            } else {
                children.insert(rest.to_owned(), EntryKind::File);
            }
        }
        Ok(children
            .into_iter()
            .map(|(name, kind)| DirEntry { name, kind })
            .collect())
    }

    fn walk_files(&self, extensions: &[&str]) -> Result<Vec<VfsPath>, VfsError> {
        let normalized = normalize_extensions(extensions);
        let map = self.lock();
        let mut files = Vec::new();
        for key in map.keys() {
            // Only directory components are checked against the skip
            // list; a regular file literally named `target` is a file.
            let directory_parts = key.split('/').collect::<Vec<_>>();
            let last_index = directory_parts.len().saturating_sub(1);
            let in_skipped_dir = directory_parts
                .iter()
                .take(last_index)
                .any(|part| SKIP_DIRS.contains(part));
            if in_skipped_dir {
                continue;
            }
            let candidate = VfsPath(key.clone());
            if matches_extension(&candidate, &normalized) {
                files.push(candidate);
            }
        }
        files.sort();
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Self-cleaning temp directory for filesystem tests (no `tempfile`
    /// dependency in this crate).
    struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("dabi_vfs_test_{label}_{}_{n}", std::process::id()));
            fs::create_dir_all(&path).expect("create temp root");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn vfs(&self) -> FsVfs {
            FsVfs::new(&self.path).expect("mount temp root")
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    // -- VfsPath normalization and rejection --

    #[test]
    fn vfs_path_normalizes_relative_slashes_and_dots() {
        let cases = [
            ("", ""),
            (".", ""),
            ("./", ""),
            ("a", "a"),
            ("a/b.txt", "a/b.txt"),
            ("a//b", "a/b"),
            ("./a/./b/", "a/b"),
            ("a/b/", "a/b"),
            ("a/.../b", "a/.../b"),
            ("a/..b/c..", "a/..b/c.."),
        ];
        for (raw, expected) in cases {
            let path = VfsPath::parse(raw).expect("valid path");
            assert_eq!(path.as_str(), expected, "raw: {raw:?}");
            assert_eq!(path.to_string(), expected, "display: {raw:?}");
            assert_eq!(path.as_ref(), expected, "as_ref: {raw:?}");
            assert_eq!(raw.parse::<VfsPath>().expect("FromStr"), path);
        }
        assert!(VfsPath::parse("").expect("root").is_root());
        assert_eq!(VfsPath::root().as_str(), "");
        assert!(!VfsPath::parse("a").expect("path").is_root());
    }

    #[test]
    fn vfs_path_rejects_traversal_absolute_prefix_backslash_and_nul() {
        let traversal = ["..", "../etc/passwd", "a/../b", "a/..", "./../x"];
        for raw in traversal {
            let error = VfsPath::parse(raw).expect_err("traversal must be rejected");
            match error {
                VfsError::InvalidPath { path, reason } => {
                    assert_eq!(path, raw);
                    assert!(
                        reason.contains("\"..\""),
                        "reason must name the bad component: {reason}"
                    );
                }
                other => panic!("expected InvalidPath for {raw:?}, got {other:?}"),
            }
        }
        let absolute = ["/", "/etc/passwd", "//server/share"];
        for raw in absolute {
            let error = VfsPath::parse(raw).expect_err("absolute must be rejected");
            assert!(
                matches!(error, VfsError::InvalidPath { .. }),
                "raw {raw:?}: {error:?}"
            );
            if let VfsError::InvalidPath { reason, .. } = error {
                assert!(reason.contains("absolute"), "reason: {reason}");
            }
        }
        let drives = ["C:", "C:/Windows", "c:foo", "Z:bar/baz"];
        for raw in drives {
            let error = VfsPath::parse(raw).expect_err("drive prefix must be rejected");
            if let VfsError::InvalidPath { reason, .. } = error {
                assert!(reason.contains("drive-letter"), "reason: {reason}");
            } else {
                panic!("expected InvalidPath for {raw:?}, got {error:?}");
            }
        }
        for raw in ["a\\b", "\\server\\share", "normal\\..\\escape"] {
            let error = VfsPath::parse(raw).expect_err("backslash must be rejected");
            if let VfsError::InvalidPath { reason, .. } = error {
                assert!(reason.contains("backslash"), "reason: {reason}");
            } else {
                panic!("expected InvalidPath for {raw:?}, got {error:?}");
            }
        }
        for raw in ["a\0b", "\0"] {
            let error = VfsPath::parse(raw).expect_err("NUL must be rejected");
            if let VfsError::InvalidPath { reason, .. } = error {
                assert!(reason.contains("NUL"), "reason: {reason}");
            } else {
                panic!("expected InvalidPath for NUL, got {error:?}");
            }
        }
    }

    #[test]
    fn vfs_path_components_and_parent() {
        let path = VfsPath::parse("a/b/c.txt").expect("valid");
        let components: Vec<&str> = path.components().collect();
        assert_eq!(components, vec!["a", "b", "c.txt"]);
        assert_eq!(VfsPath::root().components().count(), 0);

        let c = path.parent().expect("parent");
        assert_eq!(c.as_str(), "a/b");
        let b = c.parent().expect("parent");
        assert_eq!(b.as_str(), "a");
        let a = b.parent().expect("parent of top-level is root");
        assert!(a.is_root());
        assert_eq!(a.parent(), None);
    }

    // -- Shared behavior contract: FsVfs and MemVfs --

    /// Exercises the common read/write/remove [`Vfs`] contract against a
    /// fresh backend.
    fn check_core_contract(vfs: &dyn Vfs) {
        let root = VfsPath::root();
        assert!(vfs.exists(&root));
        assert!(vfs.is_dir(&root));
        assert!(!vfs.is_file(&root));
        assert_eq!(vfs.list_dir(&root).expect("root list"), Vec::new());

        // Atomic write creates missing parent directories; read back.
        let data = VfsPath::parse("scenes/level.scene.json").expect("path");
        vfs.write_atomic(&data, b"{\"v\":1}")
            .expect("write nested file");
        assert!(vfs.exists(&data));
        assert!(vfs.is_file(&data));
        assert!(!vfs.is_dir(&data));
        assert!(vfs.is_dir(&VfsPath::parse("scenes").expect("dir")));
        assert_eq!(vfs.read(&data).expect("read"), b"{\"v\":1}");
        assert_eq!(vfs.read_to_string(&data).expect("read string"), "{\"v\":1}");
        assert_eq!(vfs.metadata_len(&data).expect("len"), 7);

        // Overwrite replaces contents atomically.
        vfs.write_atomic(&data, b"replaced").expect("overwrite");
        assert_eq!(vfs.read(&data).expect("read overwritten"), b"replaced");
        assert_eq!(vfs.metadata_len(&data).expect("len"), 8);

        // Writing over a directory and over the root is rejected.
        assert_eq!(
            vfs.write_atomic(&VfsPath::parse("scenes").expect("dir"), b"x"),
            Err(VfsError::IsADirectory(
                VfsPath::parse("scenes").expect("dir")
            ))
        );
        assert_eq!(
            vfs.write_atomic(&root, b"x"),
            Err(VfsError::IsADirectory(root.clone()))
        );
        // Reading / removing a directory is rejected with IsADirectory.
        assert_eq!(
            vfs.read(&VfsPath::parse("scenes").expect("dir")),
            Err(VfsError::IsADirectory(
                VfsPath::parse("scenes").expect("dir")
            ))
        );
        assert_eq!(
            vfs.remove_file(&VfsPath::parse("scenes").expect("dir")),
            Err(VfsError::IsADirectory(
                VfsPath::parse("scenes").expect("dir")
            ))
        );
        // Missing paths.
        let missing = VfsPath::parse("nope/missing.txt").expect("path");
        assert_eq!(vfs.read(&missing), Err(VfsError::NotFound(missing.clone())));
        assert_eq!(
            vfs.metadata_len(&missing),
            Err(VfsError::NotFound(missing.clone()))
        );
        assert_eq!(
            vfs.remove_file(&missing),
            Err(VfsError::NotFound(missing.clone()))
        );
        assert!(!vfs.exists(&missing));
        assert!(!vfs.is_file(&missing));
        assert!(!vfs.is_dir(&missing));

        // Directory pointing at a file is NotADirectory.
        assert_eq!(
            vfs.list_dir(&data),
            Err(VfsError::NotADirectory(data.clone()))
        );
        // Descending under a regular file is NotADirectory with the
        // offending ancestor recovered (write, read, and list_dir).
        let file_ancestor = VfsPath::parse("scenes/level.scene.json").expect("path");
        let under_file = VfsPath::parse("scenes/level.scene.json/x").expect("path");
        assert_eq!(
            vfs.write_atomic(&under_file, b"x"),
            Err(VfsError::NotADirectory(file_ancestor.clone()))
        );
        assert_eq!(
            vfs.read(&under_file),
            Err(VfsError::NotADirectory(file_ancestor.clone()))
        );
        assert_eq!(
            vfs.list_dir(&under_file),
            Err(VfsError::NotADirectory(file_ancestor))
        );
    }

    /// Exercises the common listing and walk contract against a fresh
    /// backend (after [`check_core_contract`] has written its fixtures).
    fn check_listing_and_walk_contract(vfs: &dyn Vfs) {
        let root = VfsPath::root();

        // Sorted listing with directories and files.
        let alpha = VfsPath::parse("scenes/alpha.txt").expect("path");
        let beta = VfsPath::parse("scenes/beta.txt").expect("path");
        vfs.write_atomic(&beta, b"beta").expect("write beta");
        vfs.write_atomic(&alpha, b"alpha").expect("write alpha");
        let listed = vfs
            .list_dir(&VfsPath::parse("scenes").expect("dir"))
            .expect("list scenes");
        assert_eq!(
            listed,
            vec![
                DirEntry {
                    name: "alpha.txt".to_owned(),
                    kind: EntryKind::File,
                },
                DirEntry {
                    name: "beta.txt".to_owned(),
                    kind: EntryKind::File,
                },
                DirEntry {
                    name: "level.scene.json".to_owned(),
                    kind: EntryKind::File,
                },
            ]
        );
        assert_eq!(
            vfs.list_dir(&root).expect("list root"),
            vec![DirEntry {
                name: "scenes".to_owned(),
                kind: EntryKind::Dir,
            }]
        );

        // walk_files skips target/ and .git/ directories, supports
        // case-insensitive extensions (leading dot tolerated), and is
        // sorted; an empty filter returns every file.
        for (raw, bytes) in [
            ("target/generated.txt", "gen"),
            (".git/config.txt", "cfg"),
            ("tools/build.TXT", "build"),
            ("tools/readme.md", "readme"),
            ("plain", "no extension"),
        ] {
            vfs.write_atomic(&VfsPath::parse(raw).expect("path"), bytes.as_bytes())
                .expect("write walk fixture");
        }
        assert_eq!(
            vfs.walk_files(&["TXT"])
                .expect("walk uppercase filter")
                .iter()
                .map(VfsPath::as_str)
                .collect::<Vec<_>>(),
            vec!["scenes/alpha.txt", "scenes/beta.txt", "tools/build.TXT"]
        );
        assert_eq!(
            vfs.walk_files(&[".txt"])
                .expect("walk dotted filter")
                .iter()
                .map(VfsPath::as_str)
                .collect::<Vec<_>>(),
            vec!["scenes/alpha.txt", "scenes/beta.txt", "tools/build.TXT"]
        );
        let all: Vec<String> = vfs
            .walk_files(&[])
            .expect("walk all")
            .iter()
            .map(VfsPath::as_str)
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(
            all,
            vec![
                "plain",
                "scenes/alpha.txt",
                "scenes/beta.txt",
                "scenes/level.scene.json",
                "tools/build.TXT",
                "tools/readme.md",
            ]
        );
        assert_eq!(
            vfs.walk_files(&["md"]).expect("walk md")[0].as_str(),
            "tools/readme.md"
        );
        assert!(
            vfs.walk_files(&["none"]).expect("walk none").is_empty(),
            "unknown extension must match nothing"
        );

        // remove_file removes only the leaf and leaves parent intact.
        vfs.remove_file(&alpha).expect("remove alpha");
        assert!(!vfs.exists(&alpha));
        assert!(vfs.is_dir(&VfsPath::parse("scenes").expect("dir")));
        assert_eq!(vfs.read(&alpha), Err(VfsError::NotFound(alpha)));

        // Invalid UTF-8 read_to_string is an Io error, not a panic.
        let binary = VfsPath::parse("scenes/binary.bin").expect("path");
        vfs.write_atomic(&binary, &[0xff, 0xfe])
            .expect("write binary");
        assert!(matches!(vfs.read_to_string(&binary), Err(VfsError::Io(_))));
    }

    /// Exercises the common [`Vfs`] contract against a fresh backend.
    fn assert_common_contract(vfs: &dyn Vfs) {
        check_core_contract(vfs);
        check_listing_and_walk_contract(vfs);
    }

    #[test]
    fn mem_vfs_satisfies_common_contract() {
        let vfs = MemVfs::new();
        assert_common_contract(&vfs);
        // Default and new are equivalent empty roots.
        let fresh = MemVfs::default();
        assert!(fresh.is_dir(&VfsPath::root()));
        assert_eq!(
            fresh.list_dir(&VfsPath::root()).expect("root list"),
            Vec::new()
        );
    }

    #[test]
    fn fs_vfs_satisfies_common_contract() {
        let temp = TempRoot::new("contract");
        let vfs = temp.vfs();
        assert_common_contract(&vfs);
        // No temp sibling files left behind by atomic writes.
        let root_entries = vfs.list_dir(&VfsPath::root()).expect("root list");
        for entry in root_entries {
            assert!(
                !entry.name.contains(".tmp."),
                "leftover temp entry: {entry:?}"
            );
        }
    }

    // -- FsVfs mount and containment specifics --

    #[test]
    fn fs_vfs_new_requires_existing_directory_and_canonicalizes() {
        let temp = TempRoot::new("mount");
        let vfs = FsVfs::new(temp.path()).expect("mount dir");
        assert_eq!(
            vfs.root(),
            fs::canonicalize(temp.path()).expect("canonical")
        );

        let file = temp.path().join("plain.txt");
        fs::write(&file, b"x").expect("write file");
        match FsVfs::new(&file) {
            Err(VfsError::InvalidRoot { path, reason }) => {
                assert_eq!(path, file);
                assert!(reason.contains("not a directory"), "reason: {reason}");
            }
            other => panic!("expected InvalidRoot for file, got {other:?}"),
        }
        let missing = temp.path().join("missing-dir");
        assert!(matches!(
            FsVfs::new(&missing),
            Err(VfsError::InvalidRoot { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn fs_vfs_rejects_any_symlink_component_inside_root() {
        use std::os::unix::fs::symlink;
        let base = TempRoot::new("symlink");
        let outside_dir = base.path().join("outside");
        let root_dir = base.path().join("root");
        fs::create_dir_all(&outside_dir).expect("outside dir");
        fs::create_dir_all(&root_dir).expect("root dir");
        fs::write(outside_dir.join("secret.txt"), b"secret").expect("write secret");
        fs::write(root_dir.join("inside.txt"), b"inside").expect("write inside");
        let vfs = FsVfs::new(&root_dir).expect("mount root");

        // Escaping file symlink: rejected for read/write/resolve.
        symlink(outside_dir.join("secret.txt"), root_dir.join("escape.txt"))
            .expect("symlink escape");
        let escape = VfsPath::parse("escape.txt").expect("path");
        assert_eq!(
            vfs.resolve(&escape),
            Err(VfsError::SymlinkNotAllowed(escape.clone()))
        );
        assert_eq!(
            vfs.read(&escape),
            Err(VfsError::SymlinkNotAllowed(escape.clone()))
        );
        assert_eq!(
            vfs.write_atomic(&escape, b"overwrite"),
            Err(VfsError::SymlinkNotAllowed(escape.clone()))
        );
        assert!(!vfs.exists(&escape));
        assert!(!vfs.is_file(&escape));
        assert_eq!(
            fs::read(outside_dir.join("secret.txt")).expect("secret unchanged"),
            b"secret"
        );
        // Symlink entries are skipped in listings and walks.
        assert_eq!(
            vfs.list_dir(&VfsPath::root()).expect("root list"),
            vec![DirEntry {
                name: "inside.txt".to_owned(),
                kind: EntryKind::File,
            }]
        );
        assert_eq!(
            vfs.walk_files(&[])
                .expect("walk")
                .iter()
                .map(VfsPath::as_str)
                .collect::<Vec<_>>(),
            vec!["inside.txt"]
        );

        // Contained symlink is also rejected (deterministic policy).
        symlink(root_dir.join("inside.txt"), root_dir.join("alias.txt")).expect("symlink alias");
        let alias = VfsPath::parse("alias.txt").expect("path");
        assert_eq!(
            vfs.read(&alias),
            Err(VfsError::SymlinkNotAllowed(alias.clone()))
        );

        // Escaping directory symlink: intermediate component rejected for
        // both existing and nonexistent descendants; nothing is written
        // outside the root.
        symlink(&outside_dir, root_dir.join("escape-dir")).expect("dir symlink");
        let descendant = VfsPath::parse("escape-dir/new-file.txt").expect("path");
        assert_eq!(
            vfs.resolve(&descendant),
            Err(VfsError::SymlinkNotAllowed(descendant.clone()))
        );
        assert_eq!(
            vfs.write_atomic(&descendant, b"nope"),
            Err(VfsError::SymlinkNotAllowed(descendant.clone()))
        );
        assert!(!outside_dir.join("new-file.txt").exists());

        // Contained directory symlink is likewise rejected.
        symlink(&root_dir, root_dir.join("self-dir")).expect("self symlink");
        let contained = VfsPath::parse("self-dir/inside.txt").expect("path");
        assert_eq!(
            vfs.resolve(&contained),
            Err(VfsError::SymlinkNotAllowed(contained.clone()))
        );
    }

    #[test]
    fn fs_vfs_resolve_host_relative_absolute_inside_outside_and_traversal() {
        let base = TempRoot::new("resolve_host");
        let root_dir = base.path().join("root");
        let other_dir = base.path().join("other");
        fs::create_dir_all(root_dir.join("nested")).expect("root dirs");
        fs::create_dir_all(&other_dir).expect("other dir");
        fs::write(root_dir.join("nested/asset.glb"), b"glb").expect("write asset");
        fs::write(other_dir.join("outside.glb"), b"out").expect("write outside");
        let vfs = FsVfs::new(&root_dir).expect("mount root");
        let canonical_root = fs::canonicalize(&root_dir).expect("canonical root");

        // Relative host paths resolve lexically against the root, not cwd.
        let relative = vfs
            .resolve_host(Path::new("nested/asset.glb"))
            .expect("relative inside root");
        assert_eq!(relative, canonical_root.join("nested/asset.glb"));
        assert_eq!(
            vfs.resolve_host(Path::new("")).expect("empty is root"),
            canonical_root
        );
        assert_eq!(
            vfs.resolve_host(Path::new(".")).expect("dot is root"),
            canonical_root
        );

        // Absolute path lexically inside the canonical root is accepted.
        let absolute_inside = canonical_root.join("nested/asset.glb");
        assert_eq!(
            vfs.resolve_host(&absolute_inside)
                .expect("absolute inside root"),
            absolute_inside
        );
        assert_eq!(
            vfs.resolve_host(&canonical_root).expect("root itself"),
            canonical_root
        );

        // Absolute path outside the root is OutsideRoot.
        let absolute_outside = canonical_root
            .parent()
            .expect("root parent")
            .join("other/outside.glb");
        assert_eq!(
            vfs.resolve_host(&absolute_outside),
            Err(VfsError::OutsideRoot(
                absolute_outside.display().to_string()
            ))
        );

        // Traversal is rejected, never clamped: whether relative or
        // hidden inside an otherwise-inside absolute path.
        for raw in [
            Path::new("../other/outside.glb"),
            Path::new("nested/../../other/outside.glb"),
            Path::new("nested/../asset.glb"),
        ] {
            match vfs.resolve_host(raw) {
                Err(VfsError::InvalidPath { reason, .. }) => {
                    assert!(reason.contains(".."), "reason: {reason}");
                }
                other => panic!("expected InvalidPath for {raw:?}, got {other:?}"),
            }
        }
        let sneaky = absolute_inside
            .parent()
            .expect("parent")
            .join("../../other/outside.glb");
        assert!(matches!(
            vfs.resolve_host(&sneaky),
            Err(VfsError::InvalidPath { .. })
        ));

        // Backslash in a relative job string is rejected on every host.
        assert!(matches!(
            vfs.resolve_host(Path::new("nested\\asset.glb")),
            Err(VfsError::InvalidPath { .. })
        ));

        // A root supplied through a symlink alias is canonicalized at
        // mount; an absolute path using the alias is not under the
        // canonical root and is rejected as OutsideRoot (no host
        // canonicalize).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let alias_root = base.path().join("alias-root");
            symlink(&root_dir, &alias_root).expect("root alias symlink");
            let via_alias = FsVfs::new(&alias_root).expect("mount alias");
            assert_eq!(via_alias.root(), canonical_root);
            let alias_path = alias_root.join("nested/asset.glb");
            assert_eq!(
                via_alias.resolve_host(&alias_path),
                Err(VfsError::OutsideRoot(alias_path.display().to_string()))
            );
            // Relative paths still work through the canonical mount.
            assert_eq!(
                via_alias
                    .resolve_host(Path::new("nested/asset.glb"))
                    .expect("relative via alias mount"),
                canonical_root.join("nested/asset.glb")
            );
        }
    }

    #[test]
    fn fs_vfs_write_atomic_handles_unwritable_target_and_missing_leaf() {
        let temp = TempRoot::new("write");
        let vfs = temp.vfs();
        // Writing to a new nested path creates all intermediate dirs.
        let nested = VfsPath::parse("a/b/c/d.txt").expect("path");
        vfs.write_atomic(&nested, b"ok").expect("write nested");
        assert_eq!(vfs.read(&nested).expect("read"), b"ok");
        // Rewriting over a file with a uniquely named temp sibling works
        // repeatedly.
        for i in 0..4_u32 {
            let payload = format!("iteration {i}");
            vfs.write_atomic(&nested, payload.as_bytes())
                .expect("rewrite");
            assert_eq!(vfs.read_to_string(&nested).expect("read"), payload);
        }
        // An intermediate file blocks writes to descendants.
        let blocked = VfsPath::parse("a/b/c/d.txt/child.txt").expect("path");
        assert_eq!(
            vfs.write_atomic(&blocked, b"no"),
            Err(VfsError::NotADirectory(
                VfsPath::parse("a/b/c/d.txt").expect("path")
            ))
        );
        // Missing leaf resolve succeeds (writes need not pre-exist).
        let fresh = VfsPath::parse("fresh/leaf.bin").expect("path");
        assert_eq!(
            vfs.resolve(&fresh).expect("resolve missing leaf"),
            fs::canonicalize(temp.path())
                .expect("canonical")
                .join("fresh/leaf.bin")
        );
    }

    #[test]
    fn mem_vfs_virtual_directories_are_implicit() {
        let vfs = MemVfs::new();
        let file = VfsPath::parse("dir/sub/file.txt").expect("path");
        vfs.write_atomic(&file, b"hello").expect("write");
        assert!(vfs.is_dir(&VfsPath::parse("dir").expect("path")));
        assert!(vfs.is_dir(&VfsPath::parse("dir/sub").expect("path")));
        assert!(!vfs.is_dir(&file));
        // list_dir of a missing implicit path is NotFound.
        let missing = VfsPath::parse("dir/missing").expect("path");
        assert_eq!(vfs.list_dir(&missing), Err(VfsError::NotFound(missing)));
        // A file parent blocks descendant writes with the offending
        // ancestor in the error.
        let blocked = VfsPath::parse("dir/sub/file.txt/inner").expect("path");
        assert_eq!(
            vfs.write_atomic(&blocked, b"x"),
            Err(VfsError::NotADirectory(
                VfsPath::parse("dir/sub/file.txt").expect("path")
            ))
        );
        // Overwriting the file itself is allowed.
        vfs.write_atomic(&file, b"replaced").expect("overwrite");
        assert_eq!(vfs.read(&file).expect("read"), b"replaced");
    }
}
