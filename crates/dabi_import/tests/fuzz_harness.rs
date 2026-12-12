//! Deterministic mutation harness for the `dabi_import` parsers.
//!
//! This is the stable-toolchain fallback for the cargo-fuzz targets in
//! `crates/dabi_import/fuzz/` (see `docs/research/import-fuzzing.md`):
//! nightly plus cargo-fuzz were unavailable at authoring time, so
//! continuous libFuzzer coverage remains blocked on that toolchain.
//! What runs here instead is a seeded LCG mutator over the committed
//! fixture bytes: `MUTATION_ITERATIONS` iterations per parser, each
//! applying one of truncate / flip-bits / insert / delete, asserting
//! only that the parser returns `Ok` or `Err` and never panics.
//!
//! Seeds are committed fixtures where they exist (`fixtures/glb/Box.glb`,
//! `fixtures/obj/triangle.obj`, `fixtures/fbx/cube.fbx`). The repository
//! ships no `.wav` or `.usda` fixture file, so those two seeds are
//! synthesized deterministically in this file (a minimal valid WAV and a
//! one-triangle text USD layer) and are first asserted to import cleanly.

/// Iterations per parser. Kept identical across formats so runs are
/// comparable; see the research doc for the measured per-format counts.
const MUTATION_ITERATIONS: usize = 2000;

/// Smallest committed real GLB fixture (1 mesh), used as the GLB seed.
const GLB_SEED: &[u8] = include_bytes!("../../../fixtures/glb/Box.glb");
/// Committed hand-written OBJ triangle fixture, used as the OBJ seed.
const OBJ_SEED: &[u8] = include_bytes!("../../../fixtures/obj/triangle.obj");
/// Committed Blender-generated FBX cube fixture, used as the FBX seed.
const FBX_SEED: &[u8] = include_bytes!("../../../fixtures/fbx/cube.fbx");

/// One-triangle text USD layer, used as the USD seed (no committed
/// `.usda` fixture exists in the repository).
const USDA_SEED: &[u8] = b"#usda 1.0\ndef Mesh \"Tri\"\n{\n    float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    int[] faceVertexCounts = [3]\n    int[] faceVertexIndices = [0, 1, 2]\n}\n";

/// Knuth MMIX linear congruential generator (64-bit).
///
/// Deterministic by construction: same seed, same mutation stream, on
/// every platform and every run. Output uses a xorshift fold of the
/// high bits because the low bits of an LCG are the least random part.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        // Force odd so the generator cannot be stuck at zero.
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005);
        self.0 = self.0.wrapping_add(1_442_695_040_888_963_407);
        let mut x = self.0;
        x ^= x >> 33;
        x
    }

    /// Value in `0..n` (`0` when `n == 0`). Modulo bias is irrelevant for
    /// a deterministic panic hunt; reproducibility matters, uniformity
    /// does not.
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let modulus = u64::try_from(n).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % modulus).unwrap_or(0)
    }
}

/// Applies exactly one mutation operation (chosen by the RNG) to a copy
/// of `seed`: truncate to a random prefix, flip 1-8 random bits, insert
/// 1-16 random bytes, or delete one random span.
fn mutate(seed: &[u8], rng: &mut Lcg) -> Vec<u8> {
    let mut data = seed.to_vec();
    match rng.below(4) {
        // Truncate to a random prefix (possibly empty).
        0 => {
            let keep = rng.below(data.len() + 1);
            data.truncate(keep);
        }
        // Flip 1-8 random bits.
        1 => {
            if !data.is_empty() {
                let flips = 1 + rng.below(8);
                for _ in 0..flips {
                    let pos = rng.below(data.len());
                    if let Some(byte) = data.get_mut(pos) {
                        *byte ^= 1u8 << rng.below(8);
                    }
                }
            }
        }
        // Insert 1-16 random bytes at a random position.
        2 => {
            let count = 1 + rng.below(16);
            let pos = rng.below(data.len() + 1);
            let inserted: Vec<u8> = (0..count)
                .map(|_| u8::try_from(rng.next_u64() >> 56).unwrap_or(0))
                .collect();
            data.splice(pos..pos, inserted);
        }
        // Delete one random non-empty span.
        _ => {
            if !data.is_empty() {
                let start = rng.below(data.len());
                let count = 1 + rng.below(data.len() - start);
                data.drain(start..start + count);
            }
        }
    }
    data
}

/// Runs `MUTATION_ITERATIONS` seeded mutations of `seed` through `call`,
/// returning `(ok_count, err_count)`. A panic inside `call` fails the
/// calling test: that panic is the finding this harness exists to catch.
fn run_mutations(seed: &[u8], rng_seed: u64, label: &str, mut call: impl FnMut(&[u8]) -> bool) {
    let mut rng = Lcg::new(rng_seed);
    let (mut ok_count, mut err_count) = (0usize, 0usize);
    for _ in 0..MUTATION_ITERATIONS {
        let mutated = mutate(seed, &mut rng);
        if call(&mutated) {
            ok_count += 1;
        } else {
            err_count += 1;
        }
    }
    assert_eq!(
        ok_count + err_count,
        MUTATION_ITERATIONS,
        "{label}: iteration accounting"
    );
    eprintln!(
        "fuzz_harness {label}: {MUTATION_ITERATIONS} iterations, ok={ok_count} err={err_count}"
    );
}

/// One RIFF chunk: four-byte id + little-endian size + body + pad byte
/// when the body length is odd.
fn wav_chunk(id: [u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 9);
    out.extend_from_slice(&id);
    out.extend_from_slice(&u32::try_from(body.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

/// Minimal valid WAV seed: PCM mono 22050 Hz s16, 220 deterministic
/// sample frames. The repository ships no `.wav` fixture, so the seed
/// is synthesized here (mirroring the hand-rolled builder pattern in
/// the `audio` unit tests) instead of being read from disk.
fn wav_seed() -> Vec<u8> {
    let mut fmt_body = Vec::with_capacity(16);
    fmt_body.extend_from_slice(&1u16.to_le_bytes()); // audio format: PCM
    fmt_body.extend_from_slice(&1u16.to_le_bytes()); // channels: mono
    fmt_body.extend_from_slice(&22_050u32.to_le_bytes()); // sample rate
    fmt_body.extend_from_slice(&44_100u32.to_le_bytes()); // byte rate
    fmt_body.extend_from_slice(&2u16.to_le_bytes()); // block align
    fmt_body.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

    let mut data_body = Vec::with_capacity(440);
    for index in 0..220u32 {
        let sample = i16::try_from((index * 37) % 2000).unwrap_or(0) - 1000;
        data_body.extend_from_slice(&sample.to_le_bytes());
    }

    let fmt_chunk = wav_chunk(*b"fmt ", &fmt_body);
    let data_chunk = wav_chunk(*b"data", &data_body);
    let payload_len = 4 + fmt_chunk.len() + data_chunk.len();
    let mut out = Vec::with_capacity(payload_len + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&u32::try_from(payload_len).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&fmt_chunk);
    out.extend_from_slice(&data_chunk);
    out
}

#[test]
fn seeds_import_cleanly() {
    assert!(
        dabi_import::import_glb(GLB_SEED).is_ok(),
        "GLB seed must import before mutation"
    );
    let obj_text = String::from_utf8_lossy(OBJ_SEED);
    assert!(
        dabi_import::import_obj(&obj_text, None).is_ok(),
        "OBJ seed must import before mutation"
    );
    assert!(
        dabi_import::import_usd(USDA_SEED).is_ok(),
        "USD seed must import before mutation"
    );
    assert!(
        dabi_import::import_wav(&wav_seed()).is_ok(),
        "WAV seed must import before mutation"
    );
    assert!(
        dabi_import::import_fbx(FBX_SEED).is_ok(),
        "FBX seed must import before mutation"
    );
}

#[test]
fn glb_mutations_never_panic() {
    run_mutations(GLB_SEED, 0x474C_4221, "import_glb", |bytes| {
        dabi_import::import_glb(bytes).is_ok()
    });
}

#[test]
fn obj_mutations_never_panic() {
    run_mutations(OBJ_SEED, 0x4F42_4A21, "import_obj", |bytes| {
        let text = String::from_utf8_lossy(bytes);
        dabi_import::import_obj(&text, None).is_ok()
    });
}

#[test]
fn usd_mutations_never_panic() {
    run_mutations(USDA_SEED, 0x5553_4421, "import_usd", |bytes| {
        dabi_import::import_usd(bytes).is_ok()
    });
}

#[test]
fn wav_mutations_never_panic() {
    let seed = wav_seed();
    run_mutations(&seed, 0x5741_5621, "import_wav", |bytes| {
        dabi_import::import_wav(bytes).is_ok()
    });
}

#[test]
fn fbx_mutations_never_panic() {
    run_mutations(FBX_SEED, 0x4642_5821, "import_fbx", |bytes| {
        dabi_import::import_fbx(bytes).is_ok()
    });
}
