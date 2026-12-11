//! Integration tests for `CookKey` and the `AssetCache` blob store.
//!
//! Temp directories live under `std::env::temp_dir()` with unique names
//! (pid + clock + counter) and are removed best-effort on drop — no
//! `tempfile` dependency in this slice.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_assets::{AssetCache, CacheError, CookKey, hash_parts};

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
        let path = std::env::temp_dir().join(format!("dabi_assets_test_{label}_{pid}_{nanos}_{n}"));
        std::fs::create_dir_all(&path).expect("create unique temp dir for test");
        Self { path }
    }

    fn cache_root(&self) -> PathBuf {
        self.path.join("cache")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn shard_dir(root: &Path, key: &CookKey) -> PathBuf {
    root.join(&key.as_str()[..2])
}

fn blob_path(root: &Path, key: &CookKey) -> PathBuf {
    shard_dir(root, key).join(format!("{key}.blob"))
}

fn meta_path(root: &Path, key: &CookKey) -> PathBuf {
    shard_dir(root, key).join(format!("{key}.meta"))
}

fn has_tmp_file(dir: &Path) -> bool {
    let entries = std::fs::read_dir(dir).expect("read shard dir");
    entries
        .flatten()
        .any(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
}

fn base_key() -> CookKey {
    CookKey::compute(
        b"source bytes",
        "glb",
        "1.2.3",
        "{\"quality\":1}",
        7,
        "desktop",
    )
}

fn compute_variant(
    source: &[u8],
    importer_id: &str,
    importer_version: &str,
    settings_json: &str,
    schema_version: u32,
    target: &str,
) -> CookKey {
    CookKey::compute(
        source,
        importer_id,
        importer_version,
        settings_json,
        schema_version,
        target,
    )
}

fn is_corrupt(err: &CacheError, key: &CookKey) -> bool {
    matches!(err, CacheError::Corrupt { key: k } if k.as_str() == key.as_str())
}

#[test]
fn key_is_deterministic_and_64_lowercase_hex() {
    let a = base_key();
    let b = base_key();

    assert_eq!(a, b, "same inputs must compute the same key");
    assert_eq!(a.as_str().len(), 64, "key must be 64 hex characters");
    assert!(
        a.as_str()
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "key must be lowercase hex, got {}",
        a.as_str()
    );
    assert_eq!(format!("{a}"), a.as_str(), "Display must match as_str");
}

#[test]
fn key_changes_with_each_input() {
    let base = base_key();
    let variants = [
        // Flipped source byte.
        compute_variant(
            b"source bytez",
            "glb",
            "1.2.3",
            "{\"quality\":1}",
            7,
            "desktop",
        ),
        // Importer id.
        compute_variant(
            b"source bytes",
            "obj",
            "1.2.3",
            "{\"quality\":1}",
            7,
            "desktop",
        ),
        // Importer version.
        compute_variant(
            b"source bytes",
            "glb",
            "1.2.4",
            "{\"quality\":1}",
            7,
            "desktop",
        ),
        // Settings.
        compute_variant(
            b"source bytes",
            "glb",
            "1.2.3",
            "{\"quality\":2}",
            7,
            "desktop",
        ),
        // Schema version.
        compute_variant(
            b"source bytes",
            "glb",
            "1.2.3",
            "{\"quality\":1}",
            8,
            "desktop",
        ),
        // Target.
        compute_variant(
            b"source bytes",
            "glb",
            "1.2.3",
            "{\"quality\":1}",
            7,
            "mobile",
        ),
    ];

    for variant in &variants {
        assert_ne!(*variant, base, "every input change must change the key");
    }
}

#[test]
fn hash_parts_framing_prevents_concatenation_ambiguity() {
    let ab_c = hash_parts(&[b"ab", b"c"]);
    let a_bc = hash_parts(&[b"a", b"bc"]);

    assert_ne!(
        ab_c, a_bc,
        "[\"ab\", \"c\"] must differ from [\"a\", \"bc\"]"
    );
    assert_eq!(ab_c.len(), 64, "hash_parts returns 64 hex characters");
    // An extra empty part is a real frame, not a no-op.
    assert_ne!(
        hash_parts(&[b"x"]),
        hash_parts(&[b"", b"x"]),
        "a leading empty part must change the hash"
    );
    assert_ne!(
        hash_parts(&[]),
        hash_parts(&[b""]),
        "no parts must differ from one empty part"
    );
}

#[test]
fn from_hex_accepts_valid_key_and_roundtrips() {
    let key = base_key();
    let parsed = CookKey::from_hex(key.as_str()).expect("valid key must parse");

    assert_eq!(parsed, key);
    assert_eq!(parsed.as_str(), key.as_str());
}

#[test]
fn from_hex_rejects_invalid_table() {
    let valid = base_key();
    let upper_valid = valid.as_str().to_uppercase();
    let slash_in_64 = format!("{}/{}", "a".repeat(31), "b".repeat(32));
    let cases: Vec<String> = vec![
        String::new(),
        "abc123".to_string(),
        "a".repeat(63),
        "a".repeat(65),
        "A".repeat(64),
        upper_valid,
        "g".repeat(64),
        "z".repeat(64),
        "../".to_string(),
        "../../etc/passwd".to_string(),
        slash_in_64,
        format!("{} ", valid.as_str().trim_end()),
        format!(" {}", valid.as_str().trim_start()),
    ];

    for case in &cases {
        let err = CookKey::from_hex(case).expect_err("invalid key must be rejected");
        assert!(
            matches!(err, CacheError::InvalidKey(ref s) if s == case),
            "expected InvalidKey({case:?}), got {err:?}"
        );
    }
}

#[test]
fn put_get_roundtrip_binary_bytes() {
    let dir = TempDir::new("roundtrip");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();
    let bytes: Vec<u8> = (0_u8..=255).collect();

    cache.put(&key, &bytes).expect("put binary payload");
    let loaded = cache.get(&key).expect("get binary payload");

    assert_eq!(loaded, Some(bytes));
}

#[test]
fn empty_payload_roundtrips_as_some_empty() {
    let dir = TempDir::new("empty");
    let root = dir.cache_root();
    let cache = AssetCache::new(root.clone());
    let key = base_key();

    cache.put(&key, &[]).expect("put empty payload");
    assert_eq!(
        cache.get(&key).expect("get empty payload"),
        Some(Vec::new()),
        "empty payload must be Some(empty), distinct from a miss"
    );
}

#[test]
fn put_uses_sharded_blob_and_meta_layout() {
    let dir = TempDir::new("layout");
    let root = dir.cache_root();
    let cache = AssetCache::new(root.clone());
    let key = base_key();

    assert_eq!(cache.root(), root.as_path());
    cache.put(&key, b"payload").expect("put payload");

    assert!(
        blob_path(&root, &key).exists(),
        "blob must exist at sharded path"
    );
    assert!(
        meta_path(&root, &key).exists(),
        "meta must exist at sharded path"
    );
    let meta = std::fs::read_to_string(meta_path(&root, &key)).expect("read meta");
    assert_eq!(meta.len(), 65, "meta is 64 hex chars plus one newline");
    assert!(meta.ends_with('\n'), "meta ends with a newline");
}

#[test]
fn overwrite_same_key_replaces_bytes_and_meta() {
    let dir = TempDir::new("overwrite");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();

    cache.put(&key, b"first version").expect("put v1");
    let meta_v1 = std::fs::read(meta_path(&root, &key)).expect("read meta v1");

    cache
        .put(&key, b"second version, longer")
        .expect("put v2 over v1");
    let meta_v2 = std::fs::read(meta_path(&root, &key)).expect("read meta v2");

    assert_ne!(meta_v1, meta_v2, "meta must be updated on overwrite");
    assert_eq!(
        cache.get(&key).expect("get overwritten payload"),
        Some(b"second version, longer".to_vec())
    );
}

#[test]
fn tampered_blob_is_corrupt() {
    let dir = TempDir::new("tamper");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();
    cache.put(&key, b"integrity matters").expect("put payload");

    let mut tampered = std::fs::read(blob_path(&root, &key)).expect("read blob");
    tampered[0] ^= 0xff;
    std::fs::write(blob_path(&root, &key), &tampered).expect("tamper blob");

    let err = cache.get(&key).expect_err("tampered blob must fail");
    assert!(is_corrupt(&err, &key), "expected Corrupt, got {err:?}");
}

#[test]
fn missing_meta_with_blob_present_is_corrupt() {
    let dir = TempDir::new("nometa");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();
    cache.put(&key, b"payload").expect("put payload");

    std::fs::remove_file(meta_path(&root, &key)).expect("delete meta only");

    let err = cache.get(&key).expect_err("blob without meta must fail");
    assert!(is_corrupt(&err, &key), "expected Corrupt, got {err:?}");
    assert!(
        !cache.contains(&key),
        "orphan blob without meta is not contained"
    );
}

#[test]
fn malformed_meta_content_is_corrupt() {
    let dir = TempDir::new("badmeta");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();
    cache.put(&key, b"payload").expect("put payload");

    std::fs::write(meta_path(&root, &key), "not-a-hash\n").expect("corrupt meta");

    let err = cache.get(&key).expect_err("malformed meta must fail");
    assert!(is_corrupt(&err, &key), "expected Corrupt, got {err:?}");
}

#[test]
fn get_missing_key_is_none_including_before_root_exists() {
    let dir = TempDir::new("missing");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();

    assert!(
        !root.exists(),
        "root must not exist before the cache is used"
    );
    assert_eq!(
        cache.get(&key).expect("get from missing root"),
        None,
        "missing root must be a miss, not an error"
    );
}

#[test]
fn contains_before_and_after_put_and_after_meta_delete() {
    let dir = TempDir::new("contains");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();

    assert!(!cache.contains(&key), "empty cache contains nothing");
    cache.put(&key, b"payload").expect("put payload");
    assert!(cache.contains(&key), "stored entry is contained");

    // Blob tampering does not affect the existence-only check.
    std::fs::write(blob_path(&root, &key), b"tampered").expect("tamper blob");
    assert!(
        cache.contains(&key),
        "contains is existence-only and ignores integrity"
    );

    std::fs::remove_file(meta_path(&root, &key)).expect("delete meta");
    assert!(!cache.contains(&key), "blob without meta is not contained");
}

#[test]
fn remove_reports_existence_then_false() {
    let dir = TempDir::new("remove");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();

    assert!(
        !cache.remove(&key).expect("remove from empty cache"),
        "removing a missing key reports false"
    );
    cache.put(&key, b"payload").expect("put payload");
    assert!(
        cache.remove(&key).expect("remove stored key"),
        "removing a stored key reports true"
    );
    assert!(!blob_path(&root, &key).exists(), "blob must be deleted");
    assert!(!meta_path(&root, &key).exists(), "meta must be deleted");
    assert_eq!(cache.get(&key).expect("get after remove"), None);
    assert!(
        !cache.remove(&key).expect("remove again"),
        "second remove reports false"
    );
}

#[test]
fn orphan_meta_without_blob_is_a_miss() {
    let dir = TempDir::new("orphanmeta");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();
    cache.put(&key, b"payload").expect("put payload");

    std::fs::remove_file(blob_path(&root, &key)).expect("delete blob only");

    assert_eq!(
        cache.get(&key).expect("get with orphan meta"),
        None,
        "no blob means miss, even if an orphan meta lingers"
    );
    assert!(!cache.contains(&key), "orphan meta alone is not contained");
}

#[test]
fn put_leaves_no_tmp_files_in_shard_dir() {
    let dir = TempDir::new("notmp");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let key = base_key();

    cache.put(&key, b"payload").expect("put payload");
    assert!(
        !has_tmp_file(&shard_dir(&root, &key)),
        "no .tmp file may linger in the shard dir after put"
    );

    cache.put(&key, b"payload v2").expect("overwrite payload");
    assert!(
        !has_tmp_file(&shard_dir(&root, &key)),
        "no .tmp file may linger after overwrite either"
    );
}

#[test]
fn hand_built_invalid_keys_are_rejected_by_every_operation() {
    let dir = TempDir::new("badkeys");
    let root = dir.cache_root();
    let cache = AssetCache::new(&root);
    let traversal = CookKey("../evil".to_string());
    let upper = CookKey("A".repeat(64));

    for bad in [&traversal, &upper] {
        let put_err = cache.put(bad, b"x").expect_err("put must reject bad key");
        assert!(
            matches!(put_err, CacheError::InvalidKey(_)),
            "expected InvalidKey from put, got {put_err:?}"
        );
        let get_err = cache.get(bad).expect_err("get must reject bad key");
        assert!(
            matches!(get_err, CacheError::InvalidKey(_)),
            "expected InvalidKey from get, got {get_err:?}"
        );
        let remove_err = cache.remove(bad).expect_err("remove must reject bad key");
        assert!(
            matches!(remove_err, CacheError::InvalidKey(_)),
            "expected InvalidKey from remove, got {remove_err:?}"
        );
        assert!(
            !cache.contains(bad),
            "contains must reject bad key as false"
        );
    }

    // Nothing may have been written inside or outside the cache root.
    assert!(
        !root.exists(),
        "rejected puts must not create the cache root"
    );
    assert!(
        !dir.path.join("evil.blob").exists(),
        "traversal key must not escape the cache root"
    );
    assert!(
        !dir.path.join("evil").exists(),
        "traversal key must not create anything outside the cache root"
    );
}
