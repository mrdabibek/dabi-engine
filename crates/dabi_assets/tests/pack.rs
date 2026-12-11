//! Integration tests for the `.dabipak` v1 bundle format.
//!
//! Temp directories live under `std::env::temp_dir()` with unique
//! names (pid + clock + counter) and are removed best-effort on
//! drop — no `tempfile` dependency in this slice.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_assets::{
    CookKey, PACK_VERSION, PackError, PackReader, build_pack, read_pack_file, write_pack_file,
};

const HEADER_SIZE: usize = 24;
const INDEX_ENTRY_SIZE: usize = 144;

/// A unique temp directory, removed best-effort on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is after the Unix epoch")
            .as_nanos();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("dabi_assets_pack_{label}_{pid}_{nanos}_{n}"));
        std::fs::create_dir_all(&path).expect("create unique temp dir for test");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn hex_key(c: char) -> CookKey {
    CookKey(c.to_string().repeat(64))
}

/// Three entries in unsorted (b, a, c) input order: `a` is 5 bytes,
/// `b` is every possible byte value, `c` is empty.
fn sample_entries() -> Vec<(CookKey, Vec<u8>)> {
    vec![
        (hex_key('b'), (0_u8..=255).collect()),
        (hex_key('a'), b"alpha".to_vec()),
        (hex_key('c'), Vec::new()),
    ]
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    let arr: [u8; 4] = bytes[at..at + 4]
        .try_into()
        .expect("slice is exactly a u32 field");
    u32::from_le_bytes(arr)
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    let arr: [u8; 8] = bytes[at..at + 8]
        .try_into()
        .expect("slice is exactly a u64 field");
    u64::from_le_bytes(arr)
}

fn patch_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn patch_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn entry_offset_field(entry_index: usize) -> usize {
    HEADER_SIZE + entry_index * INDEX_ENTRY_SIZE + 64
}

#[test]
fn roundtrip_three_entries_including_empty_and_binary() {
    let entries = sample_entries();
    let bytes = build_pack(&entries).expect("build sample pack");
    let reader = PackReader::open(&bytes).expect("open sample pack");

    assert_eq!(reader.len(), 3);
    assert!(!reader.is_empty());
    assert_eq!(
        reader.keys(),
        vec![
            hex_key('a').as_str(),
            hex_key('b').as_str(),
            hex_key('c').as_str()
        ],
        "keys are returned in sorted index order"
    );
    let index = reader.entries();
    assert_eq!(index[0].key, hex_key('a').as_str());
    assert_eq!(index[0].length, 5);
    assert_eq!(index[1].key, hex_key('b').as_str());
    assert_eq!(index[1].length, 256);
    assert_eq!(index[2].key, hex_key('c').as_str());
    assert_eq!(index[2].length, 0);
    for entry in index {
        assert_eq!(entry.sha256.len(), 64, "stored checksum is 64 hex chars");
    }

    assert_eq!(
        reader.get(&hex_key('a')).expect("get a"),
        Some(b"alpha".as_slice())
    );
    let binary: Vec<u8> = (0_u8..=255).collect();
    assert_eq!(
        reader.get(&hex_key('b')).expect("get b"),
        Some(binary.as_slice())
    );
    assert_eq!(
        reader.get(&hex_key('c')).expect("get empty c"),
        Some([].as_slice()),
        "empty payload is Some(empty), distinct from a miss"
    );
}

#[test]
fn determinism_shuffled_input_produces_identical_bytes() {
    let entries = sample_entries();
    let mut shuffled = entries.clone();
    shuffled.reverse();
    shuffled.swap(0, 1);

    let first = build_pack(&entries).expect("build in input order");
    let second = build_pack(&shuffled).expect("build shuffled");
    let third = build_pack(&entries).expect("build again");

    assert_eq!(first, second, "input order must not affect pack bytes");
    assert_eq!(first, third, "building twice must be byte-identical");
}

#[test]
fn duplicate_key_is_an_error() {
    let key = hex_key('a');
    let entries = vec![
        (key.clone(), b"one".to_vec()),
        (key.clone(), b"two".to_vec()),
    ];

    let err = build_pack(&entries).expect_err("duplicate key must fail");
    assert!(
        matches!(err, PackError::DuplicateKey(ref k) if k == key.as_str()),
        "expected DuplicateKey, got {err:?}"
    );
}

#[test]
fn empty_pack_roundtrips() {
    let bytes = build_pack(&[]).expect("build empty pack");
    assert_eq!(bytes.len(), HEADER_SIZE, "empty pack is the header alone");

    let reader = PackReader::open(&bytes).expect("open empty pack");
    assert_eq!(reader.len(), 0);
    assert!(reader.is_empty());
    assert_eq!(reader.keys(), Vec::<&str>::new());
    assert_eq!(reader.get(&hex_key('a')).expect("get from empty"), None);
}

#[test]
fn corrupt_magic_is_rejected() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    bytes[0] ^= 0xff;

    let err = PackReader::open(&bytes).expect_err("bad magic must fail");
    assert!(
        matches!(err, PackError::InvalidMagic),
        "expected InvalidMagic, got {err:?}"
    );
}

#[test]
fn version_flip_is_unsupported() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    patch_u32(&mut bytes, 8, 2);

    let err = PackReader::open(&bytes).expect_err("version 2 must fail");
    assert!(
        matches!(err, PackError::UnsupportedVersion(2)),
        "expected UnsupportedVersion(2), got {err:?}"
    );
}

#[test]
fn truncated_header_and_index_are_rejected() {
    let bytes = build_pack(&sample_entries()).expect("build pack");

    let err = PackReader::open(&bytes[..10]).expect_err("short header must fail");
    assert!(
        matches!(
            err,
            PackError::Truncated {
                expected: 24,
                actual: 10
            }
        ),
        "expected Truncated for header, got {err:?}"
    );

    let err = PackReader::open(&[]).expect_err("empty input must fail");
    assert!(
        matches!(
            err,
            PackError::Truncated {
                expected: 24,
                actual: 0
            }
        ),
        "expected Truncated for empty input, got {err:?}"
    );

    let cut = HEADER_SIZE + 100;
    let expected = HEADER_SIZE + 3 * INDEX_ENTRY_SIZE;
    let err = PackReader::open(&bytes[..cut]).expect_err("partial index must fail");
    assert!(
        matches!(err, PackError::Truncated { expected: e, actual: a } if e == expected && a == cut),
        "expected Truncated for index, got {err:?}"
    );
}

#[test]
fn patched_offset_out_of_bounds_is_rejected_at_open() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    let file_len = u64::try_from(bytes.len()).expect("file length fits in u64");
    let patched = file_len + 1000;
    patch_u64(&mut bytes, entry_offset_field(0), patched);

    let err = PackReader::open(&bytes).expect_err("out-of-bounds offset must fail");
    assert!(
        matches!(err, PackError::OutOfBounds { offset: o, length: 5 } if o == patched),
        "expected OutOfBounds for patched entry, got {err:?}"
    );
}

#[test]
fn crafted_overlapping_payloads_are_rejected_at_open() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    let first_offset = read_u64(&bytes, entry_offset_field(0));
    // Point the second entry at the first entry's payload while
    // keeping its own (in-bounds) length: a crafted overlap.
    patch_u64(&mut bytes, entry_offset_field(1), first_offset);

    let err = PackReader::open(&bytes).expect_err("overlapping payloads must fail");
    assert!(
        matches!(err, PackError::OverlappingEntries),
        "expected OverlappingEntries, got {err:?}"
    );
}

#[test]
fn tampered_payload_opens_but_get_reports_checksum_mismatch() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    let first_offset =
        usize::try_from(read_u64(&bytes, entry_offset_field(0))).expect("offset fits usize");
    bytes[first_offset] ^= 0xff;

    let reader = PackReader::open(&bytes).expect("tampered payload still opens (lazy check)");
    let err = reader
        .get(&hex_key('a'))
        .expect_err("tampered payload must fail checksum");
    assert!(
        matches!(err, PackError::ChecksumMismatch { ref key } if key == hex_key('a').as_str()),
        "expected ChecksumMismatch for a, got {err:?}"
    );

    // Untouched entries remain readable.
    let binary: Vec<u8> = (0_u8..=255).collect();
    assert_eq!(
        reader.get(&hex_key('b')).expect("get b"),
        Some(binary.as_slice())
    );
    assert_eq!(
        reader.get(&hex_key('c')).expect("get c"),
        Some([].as_slice())
    );
}

#[test]
fn unknown_key_is_none() {
    let bytes = build_pack(&sample_entries()).expect("build pack");
    let reader = PackReader::open(&bytes).expect("open pack");

    assert_eq!(reader.get(&hex_key('d')).expect("get unknown"), None);
    let computed = CookKey::compute(b"never packed", "glb", "1", "{}", 1, "desktop");
    assert_eq!(reader.get(&computed).expect("get computed unknown"), None);
}

#[test]
fn unsorted_index_is_rejected_at_open() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    let first: Vec<u8> = bytes[HEADER_SIZE..HEADER_SIZE + INDEX_ENTRY_SIZE].to_vec();
    let second: Vec<u8> =
        bytes[HEADER_SIZE + INDEX_ENTRY_SIZE..HEADER_SIZE + 2 * INDEX_ENTRY_SIZE].to_vec();
    bytes[HEADER_SIZE..HEADER_SIZE + INDEX_ENTRY_SIZE].copy_from_slice(&second);
    bytes[HEADER_SIZE + INDEX_ENTRY_SIZE..HEADER_SIZE + 2 * INDEX_ENTRY_SIZE]
        .copy_from_slice(&first);

    let err = PackReader::open(&bytes).expect_err("swapped index entries must fail");
    assert!(
        matches!(err, PackError::UnsortedIndex),
        "expected UnsortedIndex, got {err:?}"
    );
}

#[test]
fn bad_index_entry_size_is_invalid_header() {
    let mut bytes = build_pack(&sample_entries()).expect("build pack");
    patch_u32(&mut bytes, 16, 100);

    let err = PackReader::open(&bytes).expect_err("entry size 100 must fail");
    assert!(
        matches!(err, PackError::InvalidHeader(_)),
        "expected InvalidHeader, got {err:?}"
    );
}

#[test]
fn header_layout_has_exact_bytes() {
    let bytes = build_pack(&sample_entries()).expect("build pack");

    assert_eq!(&bytes[0..8], b"DABIPAK\0", "magic");
    assert_eq!(read_u32(&bytes, 8), PACK_VERSION, "version field");
    assert_eq!(PACK_VERSION, 1);
    assert_eq!(read_u32(&bytes, 12), 3, "entry count");
    assert_eq!(read_u32(&bytes, 16), 144, "index entry size");
    assert_eq!(read_u32(&bytes, 20), 0, "reserved");

    let data_start = HEADER_SIZE + 3 * INDEX_ENTRY_SIZE;
    assert_eq!(bytes.len(), data_start + 5 + 256, "total size");

    // Index entry 0: key aaaa, offset data_start, length 5.
    let e0 = HEADER_SIZE;
    assert_eq!(&bytes[e0..e0 + 64], hex_key('a').as_str().as_bytes());
    assert_eq!(
        read_u64(&bytes, e0 + 64),
        u64::try_from(data_start).expect("fits")
    );
    assert_eq!(read_u64(&bytes, e0 + 72), 5);
    let sha0 = &bytes[e0 + 80..e0 + 144];
    assert!(
        sha0.iter()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "payload sha field is 64 lowercase hex chars"
    );

    // Index entry 1: key bbbb, right after a's payload, length 256.
    let e1 = HEADER_SIZE + INDEX_ENTRY_SIZE;
    assert_eq!(&bytes[e1..e1 + 64], hex_key('b').as_str().as_bytes());
    assert_eq!(
        read_u64(&bytes, e1 + 64),
        u64::try_from(data_start + 5).expect("fits")
    );
    assert_eq!(read_u64(&bytes, e1 + 72), 256);

    // Index entry 2: key cccc, empty payload at end of file.
    let e2 = HEADER_SIZE + 2 * INDEX_ENTRY_SIZE;
    assert_eq!(&bytes[e2..e2 + 64], hex_key('c').as_str().as_bytes());
    assert_eq!(
        read_u64(&bytes, e2 + 64),
        u64::try_from(data_start + 5 + 256).expect("fits")
    );
    assert_eq!(read_u64(&bytes, e2 + 72), 0);

    // Data section: payloads verbatim, in index order.
    assert_eq!(&bytes[data_start..data_start + 5], b"alpha");
    let binary: Vec<u8> = (0_u8..=255).collect();
    assert_eq!(
        &bytes[data_start + 5..data_start + 5 + 256],
        binary.as_slice()
    );
}

#[test]
fn write_and_read_pack_file_roundtrip_leaves_no_tmp() {
    let dir = TempDir::new("file");
    let entries = sample_entries();
    // Nested path also exercises parent directory creation.
    let path = dir.path.join("nested").join("bundle.dabipak");

    write_pack_file(&path, &entries).expect("write pack file");
    assert!(path.exists(), "pack file must exist after write");

    let expected = build_pack(&entries).expect("build expected bytes");
    let read_back = read_pack_file(&path).expect("read pack file");
    assert_eq!(
        read_back, expected,
        "file bytes must equal build_pack output"
    );

    let reader = PackReader::open(&read_back).expect("open read-back pack");
    assert_eq!(reader.len(), 3);
    assert_eq!(
        reader.get(&hex_key('a')).expect("get a from file pack"),
        Some(b"alpha".as_slice())
    );
    assert_eq!(
        reader.get(&hex_key('c')).expect("get c from file pack"),
        Some([].as_slice())
    );

    let dest_dir = path.parent().expect("pack path has a parent");
    let leftovers: Vec<String> = std::fs::read_dir(dest_dir)
        .expect("read dest dir")
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            std::path::Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp"))
        })
        .collect();
    assert!(
        leftovers.is_empty(),
        "no .tmp files may linger, found {leftovers:?}"
    );

    // Overwriting an existing pack replaces it (rename publish).
    let updated = vec![(hex_key('a'), b"replacement".to_vec())];
    write_pack_file(&path, &updated).expect("overwrite pack file");
    let read_back = read_pack_file(&path).expect("read overwritten pack");
    let reader = PackReader::open(&read_back).expect("open overwritten pack");
    assert_eq!(reader.len(), 1);
    assert_eq!(
        reader.get(&hex_key('a')).expect("get overwritten a"),
        Some(b"replacement".as_slice())
    );
}

#[test]
fn module_paths_and_root_reexports_agree() {
    use dabi_assets::pack::{PackReader as PackReaderViaModule, build_pack as build_via_module};

    let entries = sample_entries();
    let via_root = build_pack(&entries).expect("build via root re-export");
    let via_module = build_via_module(&entries).expect("build via module path");
    assert_eq!(via_root, via_module);

    let reader_a = PackReader::open(&via_root).expect("open via root type");
    let reader_b = PackReaderViaModule::open(&via_module).expect("open via module type");
    assert_eq!(reader_a.keys(), reader_b.keys());
}
