//! Versioned, deterministic `.dabipak` bundles (v1, spec §6.5).
//!
//! A pack bundles opaque cooked payloads under [`CookKey`]s into one
//! file with an indexed header and per-entry SHA-256 checksums. Building
//! is deterministic: entries are sorted ascending by key, so the same
//! entry set always produces byte-identical output regardless of input
//! order.
//!
//! # Byte layout (v1)
//!
//! All integers are little-endian. The header is 24 bytes:
//!
//! | Offset | Size | Type     | Value                            |
//! | ------ | ---- | -------- | -------------------------------- |
//! | 0      | 8    | bytes    | magic `DABIPAK\0`                |
//! | 8      | 4    | `u32`    | version ([`PACK_VERSION`] = 1)   |
//! | 12     | 4    | `u32`    | entry count                      |
//! | 16     | 4    | `u32`    | index entry size (144)           |
//! | 20     | 4    | `u32`    | reserved (written as 0)          |
//!
//! Immediately after the header sits the index: `entry_count` entries
//! of 144 bytes each, sorted strictly ascending by key:
//!
//! | Offset (within entry) | Size | Type       | Value                          |
//! | --------------------- | ---- | ---------- | ------------------------------ |
//! | 0                     | 64   | ASCII hex  | entry key (64 lowercase hex)   |
//! | 64                    | 8    | `u64`      | payload offset (absolute)      |
//! | 72                    | 8    | `u64`      | payload length                 |
//! | 80                    | 64   | ASCII hex  | SHA-256 of payload (64 hex)    |
//!
//! Payload bytes follow the index directly, laid out in index order.
//! An empty pack is a valid 24-byte file with an entry count of zero
//! and no index or data.
//!
//! # Validation (the bounded part)
//!
//! This slice has no compression, so there is no decompression ratio
//! to bound; "bounded" here means strict structural validation of
//! untrusted bytes in [`PackReader::open`], before any payload is
//! handed out: minimum header size, magic, version, index entry size,
//! the index fits in the file (checked arithmetic), keys strictly
//! ascending, every payload range inside the file and clear of the
//! header/index, and no two payload ranges overlap. The index
//! allocation is bounded by the input size because the entry count is
//! checked against the file length before any entry is parsed.
//! The reserved header field is ignored on read so a future minor
//! revision can use it; trailing bytes after the last payload and
//! gaps between payloads are likewise tolerated. Checksum
//! verification is lazy: `open` does not hash payloads, only
//! [`PackReader::get`] recomputes the SHA-256 of the requested
//! payload and compares it with the index (see its docs).
//!
//! # Limitations (v1, by design)
//!
//! - No compression: payloads are stored verbatim. Bounded
//!   decompression from spec §6.5 arrives with a future compressed
//!   format version, not by reinterpretation of v1 bytes.
//! - No streaming or memory mapping: a pack is held whole in memory
//!   (`&[u8]` for reading, `Vec<u8>` for building/reading files).
//! - No encryption or signing: checksums detect corruption, they do
//!   not authenticate packs against a malicious writer.
//! - Publication via [`write_pack_file`] follows the `AssetCache`
//!   pattern (temporary sibling file, `sync_all`, rename): atomic
//!   on POSIX, best-effort on Windows where rename onto an existing
//!   destination fails, and the containing directory entry is not
//!   synced after the rename.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{CookKey, is_valid_key_hex, sha256_hex};

/// Counter making temporary file names unique within a directory.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The only pack format version this slice reads and writes.
pub const PACK_VERSION: u32 = 1;

/// Magic bytes at offset 0: `DABIPAK\0`.
const MAGIC: &[u8; 8] = b"DABIPAK\0";
/// Header size in bytes.
const HEADER_SIZE: usize = 24;
/// Index entry size in bytes (64 key + 8 offset + 8 length + 64 hash).
const INDEX_ENTRY_SIZE: usize = 144;
/// Index entry size as stored in the header.
const INDEX_ENTRY_SIZE_U32: u32 = 144;
/// Header size as `u64`, for checked index-size arithmetic in `open`.
const HEADER_SIZE_U64: u64 = 24;
/// Index entry size as `u64`, for checked index-size arithmetic.
const INDEX_ENTRY_SIZE_U64: u64 = 144;

/// Errors from building, reading or writing a pack.
#[derive(Debug, thiserror::Error)]
pub enum PackError {
    /// The first 8 bytes are not the `DABIPAK\0` magic.
    #[error("invalid pack magic")]
    InvalidMagic,
    /// The header version is not supported by this reader.
    #[error("unsupported pack version: {0}")]
    UnsupportedVersion(u32),
    /// A header or index field is malformed (wrong index entry size,
    /// a key/hash that is not 64 lowercase hex characters, a size
    /// that cannot be represented, ...).
    #[error("invalid pack header: {0}")]
    InvalidHeader(&'static str),
    /// Index keys are not strictly ascending (includes duplicates).
    #[error("pack index entries are not strictly ascending by key")]
    UnsortedIndex,
    /// Two payload ranges overlap, or a payload overlaps the
    /// header/index region.
    #[error("pack entries have overlapping payload ranges")]
    OverlappingEntries,
    /// A payload range lies outside the file.
    #[error("pack entry payload out of bounds: offset {offset}, length {length}")]
    OutOfBounds {
        /// Absolute payload offset from the index.
        offset: u64,
        /// Payload length from the index.
        length: u64,
    },
    /// [`build_pack`] was given the same key twice. The payload is
    /// the duplicated 64-character hex key.
    #[error("duplicate pack key: {0}")]
    DuplicateKey(String),
    /// The payload bytes fail the SHA-256 check recorded in the
    /// index. Detected lazily by [`PackReader::get`].
    #[error("pack payload checksum mismatch for key {key}")]
    ChecksumMismatch {
        /// The 64-character lowercase hex key of the corrupt entry.
        key: String,
    },
    /// The file ends before the header or the declared index does.
    #[error("truncated pack: expected {expected} bytes, actual {actual} bytes")]
    Truncated {
        /// Bytes required (header size, or header plus full index).
        expected: usize,
        /// Bytes actually present.
        actual: usize,
    },
    /// Filesystem I/O failed (write, sync, rename, read).
    #[error("pack I/O error: {0}")]
    Io(#[from] io::Error),
}

/// One index entry: where a payload lives and what it hashes to.
///
/// `key` and `sha256` are 64-character lowercase hex strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackIndexEntry {
    /// Entry key (64 lowercase hex characters).
    pub key: String,
    /// Absolute byte offset of the payload within the pack file.
    pub offset: u64,
    /// Payload length in bytes.
    pub length: u64,
    /// SHA-256 of the payload (64 lowercase hex characters).
    pub sha256: String,
}

/// Builds a deterministic v1 pack from `entries`.
///
/// Entries are sorted ascending by key and payloads are laid out in
/// that order, so any permutation of the same entry set produces
/// identical bytes. An empty input produces a valid empty pack (the
/// 24-byte header alone). Payloads are stored verbatim — no
/// compression in v1 (see module docs).
///
/// # Errors
///
/// - [`PackError::DuplicateKey`] if two entries share a key.
/// - [`PackError::InvalidHeader`] if a key is not exactly 64
///   lowercase hex characters (the index field cannot hold it), if
///   there are more than `u32::MAX` entries, or if the pack would
///   exceed addressable size.
pub fn build_pack(entries: &[(CookKey, Vec<u8>)]) -> Result<Vec<u8>, PackError> {
    let mut sorted: Vec<&(CookKey, Vec<u8>)> = entries.iter().collect();
    sorted.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));

    let too_large = || PackError::InvalidHeader("pack too large");
    let mut previous: Option<&str> = None;
    let mut payload_total: usize = 0;
    for entry in &sorted {
        let (key, payload) = *entry;
        let key_str = key.as_str();
        if previous == Some(key_str) {
            return Err(PackError::DuplicateKey(key_str.to_owned()));
        }
        previous = Some(key_str);
        if !is_valid_key_hex(key_str) {
            return Err(PackError::InvalidHeader(
                "cook key must be exactly 64 lowercase hex characters",
            ));
        }
        payload_total = payload_total
            .checked_add(payload.len())
            .ok_or_else(too_large)?;
    }

    let entry_count = u32::try_from(sorted.len())
        .map_err(|_| PackError::InvalidHeader("too many pack entries"))?;
    let index_bytes = sorted
        .len()
        .checked_mul(INDEX_ENTRY_SIZE)
        .ok_or_else(too_large)?;
    let data_start = HEADER_SIZE.checked_add(index_bytes).ok_or_else(too_large)?;
    let capacity = data_start
        .checked_add(payload_total)
        .ok_or_else(too_large)?;

    let mut out: Vec<u8> = Vec::with_capacity(capacity);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&PACK_VERSION.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&INDEX_ENTRY_SIZE_U32.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());

    let mut offset = u64::try_from(data_start).map_err(|_| too_large())?;
    for entry in &sorted {
        let (key, payload) = *entry;
        let length = u64::try_from(payload.len()).map_err(|_| too_large())?;
        out.extend_from_slice(key.as_str().as_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(sha256_hex(payload).as_bytes());
        offset = offset.checked_add(length).ok_or_else(too_large)?;
    }
    for entry in &sorted {
        let (_, payload) = *entry;
        out.extend_from_slice(payload);
    }
    Ok(out)
}

/// Reads a fixed little-endian `u32` at `start`.
///
/// Callers validate bounds first (header length, or a parsed index
/// entry of known size), so a short slice here means malformed
/// structure rather than a short file; it is reported as
/// [`PackError::InvalidHeader`] instead of panicking.
fn u32_at(bytes: &[u8], start: usize) -> Result<u32, PackError> {
    let raw = bytes
        .get(start..start.saturating_add(4))
        .ok_or(PackError::InvalidHeader("malformed pack structure"))?;
    let arr: [u8; 4] = raw
        .try_into()
        .map_err(|_| PackError::InvalidHeader("malformed pack structure"))?;
    Ok(u32::from_le_bytes(arr))
}

/// Reads a fixed little-endian `u64` at `start`. See [`u32_at`].
fn u64_at(bytes: &[u8], start: usize) -> Result<u64, PackError> {
    let raw = bytes
        .get(start..start.saturating_add(8))
        .ok_or(PackError::InvalidHeader("malformed pack structure"))?;
    let arr: [u8; 8] = raw
        .try_into()
        .map_err(|_| PackError::InvalidHeader("malformed pack structure"))?;
    Ok(u64::from_le_bytes(arr))
}

/// Validates a 64-byte index field as ASCII lowercase hex and
/// returns it as a string.
fn hex64_at(bytes: &[u8], start: usize, what: &'static str) -> Result<String, PackError> {
    let raw = bytes
        .get(start..start.saturating_add(64))
        .ok_or(PackError::InvalidHeader(what))?;
    let text = std::str::from_utf8(raw).map_err(|_| PackError::InvalidHeader(what))?;
    if is_valid_key_hex(text) {
        Ok(text.to_owned())
    } else {
        Err(PackError::InvalidHeader(what))
    }
}

/// Parses `count` index entries from the region right after the
/// header. The caller has already checked that the full index fits
/// within `bytes` (`data_start` is its end), so `count` — and the
/// allocation made for it here — is bounded by the input size.
fn parse_index(
    bytes: &[u8],
    count: usize,
    data_start: usize,
) -> Result<Vec<PackIndexEntry>, PackError> {
    let mut index: Vec<PackIndexEntry> = Vec::with_capacity(count);
    for i in 0..count {
        let start = HEADER_SIZE.saturating_add(i.saturating_mul(INDEX_ENTRY_SIZE));
        let entry = bytes
            .get(start..start.saturating_add(INDEX_ENTRY_SIZE))
            .ok_or(PackError::Truncated {
                expected: data_start,
                actual: bytes.len(),
            })?;
        index.push(PackIndexEntry {
            key: hex64_at(entry, 0, "index key is not 64 lowercase hex characters")?,
            offset: u64_at(entry, 64)?,
            length: u64_at(entry, 72)?,
            sha256: hex64_at(
                entry,
                80,
                "index payload sha256 is not 64 lowercase hex characters",
            )?,
        });
    }
    Ok(index)
}

/// Checks that every payload range lies within the file, clear of
/// the header/index region, and disjoint from every other payload.
fn validate_payload_ranges(
    index: &[PackIndexEntry],
    file_len: u64,
    data_start_u64: u64,
) -> Result<(), PackError> {
    for entry in index {
        let end = entry
            .offset
            .checked_add(entry.length)
            .ok_or(PackError::OutOfBounds {
                offset: entry.offset,
                length: entry.length,
            })?;
        if end > file_len {
            return Err(PackError::OutOfBounds {
                offset: entry.offset,
                length: entry.length,
            });
        }
        if entry.length > 0 && entry.offset < data_start_u64 {
            return Err(PackError::OverlappingEntries);
        }
    }

    // Overlap between payloads of different entries. Zero-length
    // ranges occupy no bytes and never overlap anything.
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(index.len());
    for entry in index {
        if entry.length > 0
            && let Some(end) = entry.offset.checked_add(entry.length)
        {
            ranges.push((entry.offset, end));
        }
    }
    ranges.sort_unstable();
    let mut prev_end: Option<u64> = None;
    for (start, end) in ranges {
        if let Some(prev) = prev_end
            && start < prev
        {
            return Err(PackError::OverlappingEntries);
        }
        prev_end = Some(end);
    }
    Ok(())
}

/// A validated view over pack bytes: header and index checked,
/// payload contents unchecked until [`get`](Self::get).
#[derive(Debug)]
pub struct PackReader<'a> {
    bytes: &'a [u8],
    index: Vec<PackIndexEntry>,
}

impl<'a> PackReader<'a> {
    /// Opens `bytes` as a v1 pack, validating its structure.
    ///
    /// Checks, in order: at least a full header is present, the
    /// magic matches, the version is [`PACK_VERSION`], the index
    /// entry size is 144, the declared index fits in the file
    /// (checked arithmetic), index keys are strictly ascending,
    /// every payload range lies within the file and clear of the
    /// header/index, and no payload ranges overlap. Payload
    /// checksums are *not* verified here (lazy verification: see
    /// [`get`](Self::get)), so a pack with tampered payload bytes
    /// opens successfully and fails per-entry at `get` time.
    ///
    /// # Errors
    ///
    /// - [`PackError::Truncated`] if the header or index is cut off.
    /// - [`PackError::InvalidMagic`] if the magic does not match.
    /// - [`PackError::UnsupportedVersion`] if the version is not 1.
    /// - [`PackError::InvalidHeader`] if the index entry size is not
    ///   144, or a key/hash field in the index is not 64 lowercase
    ///   hex characters.
    /// - [`PackError::UnsortedIndex`] if keys are not strictly
    ///   ascending.
    /// - [`PackError::OutOfBounds`] if a payload range (or its end)
    ///   lies outside the file.
    /// - [`PackError::OverlappingEntries`] if payload ranges
    ///   overlap each other or the header/index region.
    pub fn open(bytes: &'a [u8]) -> Result<Self, PackError> {
        if bytes.len() < HEADER_SIZE {
            return Err(PackError::Truncated {
                expected: HEADER_SIZE,
                actual: bytes.len(),
            });
        }
        let magic = bytes
            .get(..8)
            .ok_or(PackError::InvalidHeader("malformed pack structure"))?;
        if magic != MAGIC.as_slice() {
            return Err(PackError::InvalidMagic);
        }
        let version = u32_at(bytes, 8)?;
        if version != PACK_VERSION {
            return Err(PackError::UnsupportedVersion(version));
        }
        let entry_size = u32_at(bytes, 16)?;
        if entry_size != INDEX_ENTRY_SIZE_U32 {
            return Err(PackError::InvalidHeader("index entry size must be 144"));
        }
        let entry_count = u32_at(bytes, 12)?;

        // Checked index size: entry_count is a u32, so the product
        // always fits in u64; comparing in u64 bounds the allocation
        // below by the actual file size.
        let file_len =
            u64::try_from(bytes.len()).map_err(|_| PackError::InvalidHeader("pack too large"))?;
        let expected = u64::from(entry_count)
            .checked_mul(INDEX_ENTRY_SIZE_U64)
            .and_then(|n| n.checked_add(HEADER_SIZE_U64))
            .ok_or(PackError::Truncated {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
        if expected > file_len {
            return Err(PackError::Truncated {
                expected: usize::try_from(expected).unwrap_or(usize::MAX),
                actual: bytes.len(),
            });
        }
        let data_start = usize::try_from(expected).map_err(|_| PackError::Truncated {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
        let data_start_u64 =
            u64::try_from(data_start).map_err(|_| PackError::InvalidHeader("pack too large"))?;

        let count = usize::try_from(entry_count).map_err(|_| PackError::Truncated {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
        let index = parse_index(bytes, count, data_start)?;

        for pair in index.windows(2) {
            let [prev, cur] = pair else { continue };
            if cur.key.as_str() <= prev.key.as_str() {
                return Err(PackError::UnsortedIndex);
            }
        }

        validate_payload_ranges(&index, file_len, data_start_u64)?;

        Ok(Self { bytes, index })
    }

    /// The validated index entries, in ascending key order.
    #[must_use]
    pub fn entries(&self) -> &[PackIndexEntry] {
        &self.index
    }

    /// Entry keys in ascending order.
    #[must_use]
    pub fn keys(&self) -> Vec<&str> {
        self.index.iter().map(|entry| entry.key.as_str()).collect()
    }

    /// Number of entries in the pack.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the pack has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the payload for `key`, verifying its checksum.
    ///
    /// Binary search over the index; a missing key is `Ok(None)`.
    /// Verification is lazy — it happens here, per requested entry,
    /// not at [`open`](Self::open) — so a corrupt entry fails only
    /// its own lookup and leaves other entries readable. An empty
    /// payload is `Ok(Some(&[]))`, distinct from a miss.
    ///
    /// # Errors
    ///
    /// - [`PackError::ChecksumMismatch`] if the payload's SHA-256
    ///   does not match the index.
    /// - [`PackError::OutOfBounds`] if the stored range no longer
    ///   fits the buffer (cannot happen for a pack that passed
    ///   `open` on the same bytes; kept panic-free regardless).
    pub fn get(&self, key: &CookKey) -> Result<Option<&'a [u8]>, PackError> {
        let Ok(idx) = self
            .index
            .binary_search_by(|entry| entry.key.as_str().cmp(key.as_str()))
        else {
            return Ok(None);
        };
        let entry = self
            .index
            .get(idx)
            .ok_or(PackError::InvalidHeader("index entry missing"))?;

        let out_of_bounds = || PackError::OutOfBounds {
            offset: entry.offset,
            length: entry.length,
        };
        let end_u64 = entry
            .offset
            .checked_add(entry.length)
            .ok_or_else(out_of_bounds)?;
        let start = usize::try_from(entry.offset).map_err(|_| out_of_bounds())?;
        let end = usize::try_from(end_u64).map_err(|_| out_of_bounds())?;
        let all_bytes: &'a [u8] = self.bytes;
        let payload = all_bytes.get(start..end).ok_or_else(out_of_bounds)?;
        if sha256_hex(payload) != entry.sha256.as_str() {
            return Err(PackError::ChecksumMismatch {
                key: entry.key.clone(),
            });
        }
        // `payload` borrows from `self.bytes` (`'a`), not from
        // `&self`, so it can outlive this call independently.
        Ok(Some(payload))
    }
}

/// Builds a pack and publishes it at `path` atomically.
///
/// The pack is built with [`build_pack`], written to a unique
/// temporary sibling file in the destination directory, synced with
/// `sync_all`, then renamed over `path` (the same publish pattern as
/// `AssetCache::put`: atomic on POSIX, best-effort on Windows). The
/// parent directory is created if needed. On error the temporary
/// file is removed best-effort and any previous file at `path` is
/// left untouched.
///
/// # Errors
///
/// Everything [`build_pack`] can return, plus [`PackError::Io`] if
/// creating directories, writing, syncing or renaming fails.
pub fn write_pack_file(
    path: impl AsRef<Path>,
    entries: &[(CookKey, Vec<u8>)],
) -> Result<(), PackError> {
    let path = path.as_ref();
    let bytes = build_pack(entries)?;

    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        std::fs::create_dir_all(parent)?;
    }
    let dir: &Path = parent.unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("pack");
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = dir.join(format!(".{file_name}.{pid}.{n}.tmp"));

    let write_result = (|| -> Result<(), PackError> {
        let mut file = File::create(&tmp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(PackError::Io(err));
    }
    Ok(())
}

/// Reads a whole pack file into memory.
///
/// Pair with [`PackReader::open`] to validate and query it. The
/// bytes are returned unverified; structural validation is
/// `PackReader::open`'s job.
///
/// # Errors
///
/// [`PackError::Io`] if the file cannot be read.
pub fn read_pack_file(path: impl AsRef<Path>) -> Result<Vec<u8>, PackError> {
    Ok(std::fs::read(path.as_ref())?)
}
