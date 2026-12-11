//! Dabi Engine content-addressed asset cache (Tier 3): cook keys plus
//! an atomic blob store (Phase 2 slice).
//!
//! This crate is a pure bytes store. It computes a [`CookKey`] from the
//! inputs that determine a cooked asset (spec §6.3: source bytes,
//! dependency hashes, importer identity and version, settings, schema
//! version and target), and it stores/loads opaque cooked bytes under
//! that key. Importer orchestration — probing, importing, transforming
//! and deciding which bytes to cook — belongs to a future Tier 4 cook
//! crate; this crate deliberately does not depend on `dabi_import` or
//! `dabi_asset_types`. A future cook crate can fold dependency hashes
//! into a key with [`hash_parts`] and call [`AssetCache::put`] /
//! [`AssetCache::get`].
//!
//! # On-disk layout and integrity
//!
//! Each entry lives in a two-hex-digit shard directory:
//!
//! ```text
//! <root>/<key[0..2]>/<key>.blob   cooked bytes
//! <root>/<key[0..2]>/<key>.meta   payload SHA-256 hex + "\n" (sidecar)
//! ```
//!
//! The key hashes the cook *inputs*, not the payload, so payload bytes
//! and key generally differ. Integrity is therefore provided by the
//! `.meta` sidecar: [`AssetCache::put`] records the SHA-256 of the
//! payload and [`AssetCache::get`] recomputes it and compares, returning
//! [`CacheError::Corrupt`] on any mismatch, on malformed meta content,
//! or when a blob exists without its meta file.
//!
//! Publication is atomic per file, following the `dabi_scene` pattern:
//! bytes are written to a temporary file in the shard directory, synced
//! with `sync_all`, then renamed over the destination (blob first, meta
//! second). Honest crash-window accounting for this v1 design:
//!
//! - The meta rename is the commit point. A crash before it on a first
//!   `put` leaves an orphan blob without meta: `get` reports it as
//!   [`CacheError::Corrupt`] (never as a miss, never as valid data) and
//!   `contains` reports `false`.
//! - A crash between the blob and meta renames on an *overwrite* leaves
//!   the new blob beside the old meta: `get` detects the hash mismatch
//!   and returns [`CacheError::Corrupt`]. Two files cannot be renamed
//!   atomically as a pair, so this window cannot be closed with plain
//!   renames; corruption is detectable, never silent wrong data.
//! - The containing directory entry is not synced after renames, so a
//!   power loss could still lose a rename itself on some filesystems
//!   (same caveat as `dabi_scene`).
//! - On Windows, `rename` onto an existing destination fails rather
//!   than replacing it, so overwrite-by-rename is POSIX-atomic and
//!   Windows-best-effort until a platform replace step exists.
//! - Temporary names are unique per `put` within a shard directory, so
//!   concurrent puts of different keys do not collide; a crash may
//!   orphan `.tmp` files, which are ignored by readers. Callers should
//!   still serialize concurrent puts of the *same* key.
//!
//! # Limitations (v1, by design)
//!
//! - No eviction or pruning: the cache only grows via `put`/`remove`.
//! - No compression, encryption or chunking: blobs are stored verbatim.
//! - No importer orchestration and no previous-valid fallback (spec
//!   §6.3): keeping the previous valid key/asset to fall back to after
//!   a failed cook is the future cook crate's job; this store only
//!   guarantees that a torn entry reads back as [`CacheError::Corrupt`]
//!   instead of plausible-but-wrong bytes.
//! - No locking: single-process writer assumption for a given key.
//!
//! # Key framing
//!
//! [`hash_parts`] hashes a sequence of byte parts by feeding SHA-256,
//! for each part in order, its length as `u64` little-endian followed
//! by the part bytes. Length-prefix framing makes concatenation
//! ambiguity impossible: `["ab", "c"]` and `["a", "bc"]` hash
//! differently. [`CookKey::compute`] is defined in terms of
//! `hash_parts` over six fields in a fixed order (see its docs), so a
//! cook crate can reproduce or extend the framing deterministically.

#![forbid(unsafe_code)]

pub mod pack;

pub use pack::{
    PACK_VERSION, PackError, PackIndexEntry, PackReader, build_pack, read_pack_file,
    write_pack_file,
};

use std::fmt;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

/// Counter making temporary file names unique within a shard directory.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Errors from [`CookKey`] construction and [`AssetCache`] operations.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// The key string is not exactly 64 lowercase hex characters
    /// (wrong length, uppercase, non-hex, or traversal-shaped input).
    /// The payload is the offending string, verbatim.
    #[error("invalid cook key: {0:?}")]
    InvalidKey(String),
    /// A stored entry failed its integrity check: the payload hash does
    /// not match the `.meta` sidecar, the meta content is malformed, or
    /// a blob exists without its meta file. The payload is the entry key.
    #[error("corrupt cache entry for key {key}")]
    Corrupt {
        /// The 64-character lowercase hex key of the corrupt entry.
        key: String,
    },
    /// Filesystem I/O failed (create, write, sync, rename, read, remove).
    #[error("asset cache I/O error: {0}")]
    Io(#[from] io::Error),
}

/// A content-addressed cook key: the lowercase hex SHA-256 (exactly 64
/// hex characters) of the length-prefixed cook inputs.
///
/// The field is public per the Phase 2 API contract, which means a
/// caller *can* construct an arbitrary `CookKey` directly. Every
/// [`AssetCache`] operation re-validates the string before using it in
/// a path, so a hand-built key still cannot escape the cache root:
/// invalid keys are rejected with [`CacheError::InvalidKey`] (or
/// `false` from [`AssetCache::contains`]). Prefer
/// [`CookKey::compute`] or [`CookKey::from_hex`] to obtain valid keys.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CookKey(pub String);

impl CookKey {
    /// Computes the cook key for one set of cook inputs.
    ///
    /// The hashed byte stream is [`hash_parts`] framing (per part:
    /// `u64` little-endian length, then the bytes) over six fields in
    /// this exact order:
    ///
    /// 1. `source` — the source asset bytes.
    /// 2. `importer_id` — stable importer identifier, UTF-8 bytes.
    /// 3. `importer_version` — importer version string, UTF-8 bytes.
    /// 4. `settings_json` — canonical settings JSON, UTF-8 bytes.
    /// 5. `schema_version` — as 8-byte `u64` little-endian.
    /// 6. `target` — target platform string, UTF-8 bytes.
    ///
    /// Dependency hashes are folded in by a future cook crate by
    /// calling [`hash_parts`] over additional parts (e.g. dependency
    /// payload hashes) and using the result as an input here; this
    /// function itself takes no dependency list.
    #[must_use]
    pub fn compute(
        source: &[u8],
        importer_id: &str,
        importer_version: &str,
        settings_json: &str,
        schema_version: u32,
        target: &str,
    ) -> Self {
        let schema_bytes = u64::from(schema_version).to_le_bytes();
        let parts: [&[u8]; 6] = [
            source,
            importer_id.as_bytes(),
            importer_version.as_bytes(),
            settings_json.as_bytes(),
            &schema_bytes,
            target.as_bytes(),
        ];
        Self(hash_parts(&parts))
    }

    /// Validates `text` as a cook key: exactly 64 lowercase hex
    /// characters (`0-9`, `a-f`). Uppercase, wrong length, non-hex and
    /// traversal-shaped strings (`"../..."`) are all rejected.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidKey`] if `text` is not exactly 64
    /// lowercase hex characters.
    pub fn from_hex(text: &str) -> Result<Self, CacheError> {
        validate_key_str(text)?;
        Ok(Self(text.to_owned()))
    }

    /// Returns the key as its 64-character lowercase hex string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CookKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Hashes `parts` with length-prefix framing and returns the lowercase
/// hex SHA-256 (64 characters).
///
/// Framing: for each part, in order, feed SHA-256 the part length as
/// `u64` little-endian, then the part bytes. Two different part
/// sequences therefore never produce the same hashed byte stream by
/// construction (barring a SHA-256 collision), so `["ab", "c"]` and
/// `["a", "bc"]` hash differently, and an extra empty part changes the
/// hash. A future cook crate folds dependency hashes in by including
/// each dependency (or its hash) as an additional part.
#[must_use]
pub fn hash_parts(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        // Length of a slice already in memory always fits in u64.
        let len = u64::try_from(part.len()).unwrap_or(u64::MAX);
        hasher.update(len.to_le_bytes());
        hasher.update(part);
    }
    to_hex(&hasher.finalize())
}

/// Lowercase-hex encodes `bytes` (no separators).
fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

/// Lowercase-hex SHA-256 of a single byte slice (plain, unframed: one
/// field needs no framing).
fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

/// Returns `true` iff `text` is exactly 64 lowercase hex characters.
fn is_valid_key_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Validates a key string, mapping failure to [`CacheError::InvalidKey`].
fn validate_key_str(text: &str) -> Result<(), CacheError> {
    if is_valid_key_hex(text) {
        Ok(())
    } else {
        Err(CacheError::InvalidKey(text.to_owned()))
    }
}

/// The two-character shard prefix of a *validated* key. Callers must
/// validate first (every public operation does); the fallback keeps
/// this helper panic-free even if that invariant is ever broken.
fn shard_prefix(key: &str) -> &str {
    key.get(..2).unwrap_or_default()
}

/// A content-addressed blob cache rooted at a directory.
///
/// See the crate-level docs for the on-disk layout, the integrity
/// model, the crash window, and the v1 limitations (no eviction, no
/// compression, no importer orchestration).
#[derive(Debug, Clone)]
pub struct AssetCache {
    root: PathBuf,
}

impl AssetCache {
    /// Creates a cache handle rooted at `root`. The directory is not
    /// created here; [`put`](Self::put) creates `root` and the shard
    /// directory on demand, and reads from a missing root behave as
    /// misses.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Returns the cache root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Shard directory for a validated key: `<root>/<key[0..2]>`.
    fn shard_dir(&self, key: &CookKey) -> PathBuf {
        self.root.join(shard_prefix(key.as_str()))
    }

    /// Blob path for a validated key: `<shard>/<key>.blob`.
    fn blob_path(&self, key: &CookKey) -> PathBuf {
        self.shard_dir(key).join(format!("{key}.blob"))
    }

    /// Meta sidecar path for a validated key: `<shard>/<key>.meta`.
    fn meta_path(&self, key: &CookKey) -> PathBuf {
        self.shard_dir(key).join(format!("{key}.meta"))
    }

    /// Stores `bytes` under `key`, replacing any previous entry.
    ///
    /// The payload SHA-256 is recorded in the `.meta` sidecar. Both
    /// files are written to temporary names in the shard directory and
    /// synced before being renamed into place (blob first, meta last;
    /// the meta rename is the commit point — see crate docs for the
    /// crash window). Creates the root and shard directories as
    /// needed. On error, an existing entry for `key` is left as-is
    /// except for the documented torn-overwrite window, and temporary
    /// files are removed best-effort.
    ///
    /// # Errors
    ///
    /// - [`CacheError::InvalidKey`] if `key` is not 64 lowercase hex.
    /// - [`CacheError::Io`] if creating directories/files, writing,
    ///   syncing or renaming fails.
    pub fn put(&self, key: &CookKey, bytes: &[u8]) -> Result<(), CacheError> {
        validate_key_str(key.as_str())?;
        let shard_dir = self.shard_dir(key);
        std::fs::create_dir_all(&shard_dir)?;

        let blob_path = self.blob_path(key);
        let meta_path = self.meta_path(key);
        let payload_hash = sha256_hex(bytes);
        let meta_bytes = format!("{payload_hash}\n").into_bytes();

        // Unique sibling temp names in the shard dir: same filesystem
        // as the destinations, which is what makes rename atomic on
        // POSIX (same pattern as `dabi_scene::save_scene`).
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let blob_tmp = shard_dir.join(format!("{key}.{pid}.{n}.blob.tmp"));
        let meta_tmp = shard_dir.join(format!("{key}.{pid}.{n}.meta.tmp"));

        // Write + sync both temp files first; any failure leaves the
        // existing entry untouched.
        let write_result = (|| -> Result<(), CacheError> {
            {
                let mut file = File::create(&blob_tmp)?;
                file.write_all(bytes)?;
                file.sync_all()?;
            }
            {
                let mut file = File::create(&meta_tmp)?;
                file.write_all(&meta_bytes)?;
                file.sync_all()?;
            }
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = std::fs::remove_file(&blob_tmp);
            let _ = std::fs::remove_file(&meta_tmp);
            return Err(err);
        }

        // Publish: blob first, meta last (commit point).
        if let Err(err) = std::fs::rename(&blob_tmp, &blob_path) {
            let _ = std::fs::remove_file(&blob_tmp);
            let _ = std::fs::remove_file(&meta_tmp);
            return Err(CacheError::Io(err));
        }
        if let Err(err) = std::fs::rename(&meta_tmp, &meta_path) {
            // The blob is already published; without its meta, `get`
            // reports Corrupt rather than serving unverified bytes.
            let _ = std::fs::remove_file(&meta_tmp);
            return Err(CacheError::Io(err));
        }
        Ok(())
    }

    /// Loads the bytes stored under `key`, verifying integrity.
    ///
    /// Returns `Ok(None)` when no blob exists for `key` (a cache miss,
    /// including when the cache root does not exist yet, or when only
    /// an orphan meta file lingers after an interrupted `remove`). An
    /// empty payload is `Ok(Some(vec![]))`, distinct from a miss.
    ///
    /// # Errors
    ///
    /// - [`CacheError::InvalidKey`] if `key` is not 64 lowercase hex.
    /// - [`CacheError::Corrupt`] if the blob exists but its meta file
    ///   is missing or malformed, or the recomputed payload SHA-256
    ///   does not match the meta sidecar.
    /// - [`CacheError::Io`] if reading the blob or meta fails for a
    ///   reason other than absence.
    pub fn get(&self, key: &CookKey) -> Result<Option<Vec<u8>>, CacheError> {
        validate_key_str(key.as_str())?;
        let corrupt = || CacheError::Corrupt {
            key: key.as_str().to_owned(),
        };

        let bytes = match std::fs::read(self.blob_path(key)) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(CacheError::Io(err)),
        };

        let meta_text = match std::fs::read_to_string(self.meta_path(key)) {
            Ok(text) => text,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(corrupt());
            }
            Err(err) => return Err(CacheError::Io(err)),
        };
        let expected = meta_text.trim_end();
        if validate_key_str(expected).is_err() {
            return Err(corrupt());
        }
        if sha256_hex(&bytes) != expected {
            return Err(corrupt());
        }
        Ok(Some(bytes))
    }

    /// Returns `true` iff both the blob and meta files for `key`
    /// exist. This is an existence check only: it does not read or
    /// verify content, so a tampered blob still reports `true` while
    /// `get` would return [`CacheError::Corrupt`]. An orphan blob
    /// without meta reports `false`. Invalid keys report `false`.
    #[must_use]
    pub fn contains(&self, key: &CookKey) -> bool {
        if validate_key_str(key.as_str()).is_err() {
            return false;
        }
        self.blob_path(key).exists() && self.meta_path(key).exists()
    }

    /// Removes the blob and meta files for `key` (blob first, so an
    /// interruption leaves at most an ignored orphan meta) and reports
    /// whether anything existed. Removing a missing key is `Ok(false)`,
    /// including when the cache root does not exist yet.
    ///
    /// # Errors
    ///
    /// - [`CacheError::InvalidKey`] if `key` is not 64 lowercase hex.
    /// - [`CacheError::Io`] if a deletion fails (a partial removal may
    ///   already have happened in that case).
    pub fn remove(&self, key: &CookKey) -> Result<bool, CacheError> {
        validate_key_str(key.as_str())?;
        let blob_path = self.blob_path(key);
        let meta_path = self.meta_path(key);
        let existed = blob_path.exists() || meta_path.exists();
        for path in [&blob_path, &meta_path] {
            match std::fs::remove_file(path) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(CacheError::Io(err)),
            }
        }
        Ok(existed)
    }
}
