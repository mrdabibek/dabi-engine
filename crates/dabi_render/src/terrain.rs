//! Procedural heightfield terrain mesh generation (v1, single mesh).
//!
//! [`generate_terrain`] builds one square heightfield [`MeshData`] in the
//! XZ plane (right-handed, Y-up, `-Z` forward: `x` east, `z` toward the
//! viewer/south, height along `+Y`). This is the CPU mesh-generation
//! slice only — deliberately **not** terrain rendering, chunks, skirts,
//! LOD, sculpting/painting, erosion, collision-mesh export, or a
//! physics heightfield collider (spec §7 lists "terrain
//! chunks/sculpt/paint" as progressive future work). One mesh covers
//! the whole `size` x `size` square; chunked/streamed terrain is a
//! later extension built on the same [`height_at`] sample function.
//!
//! # Determinism and noise formula (exact)
//!
//! No external crates, no RNG state, no hash-map iteration: every
//! height comes from one pure sampling function ([`height_at`], via the
//! private `sample_height` it shares with [`generate_terrain`], so
//! mesh vertices and gameplay/physics samples taken through
//! `height_at` agree bit-for-bit at the same `(x, z)`), evaluated in a
//! fixed loop order. For a config with `size`, `seed`, `octaves`,
//! `base_height`, `amplitude`:
//!
//! 1. Normalized coordinates `nx = x / size + 0.5`,
//!    `nz = z / size + 0.5` (so the terrain square maps to
//!    `nx, nz in [0, 1]`; sampling outside the square is *not*
//!    clamped — the same formula continues).
//! 2. Octaves `o = 0 .. octaves`, frequency starting at
//!    `BASE_CELLS_ACROSS = 4.0` lattice cells across the terrain and
//!    doubling per octave (`freq_{o+1} = 2 * freq_o`, i.e. `4, 8,
//!    16, ...`), weight starting at `1.0` and halving per octave
//!    (`weight_{o+1} = 0.5 * weight_o`, i.e. `1, 0.5, 0.25, ...`).
//!    Each octave samples 2D value noise (below) at
//!    `(nx * freq_o, nz * freq_o)` with the config `seed` and the
//!    octave index as a hash salt.
//! 3. `noise = (Σ_o weight_o * n_o) / (Σ_o weight_o)`, a weighted
//!    average in `[0, 1]`.
//! 4. `height = base_height + (noise - 0.5) * 2.0 * amplitude`, so
//!    heights lie in `[base_height - amplitude,
//!    base_height + amplitude]` (both bounds inclusive in exact
//!    arithmetic; `amplitude = 0` gives exactly `base_height`).
//!
//! Value noise for one octave: the lattice cell containing the sample
//! point has corners at integer lattice coordinates; each corner's
//! value is `hash2` (Wang-hash finalizer over the seeded, salted
//! lattice coordinates, top 24 bits scaled by `2^-24`, hence in
//! `[0, 1)` and exactly representable in `f32`). Corner values are
//! bilinearly interpolated with smoothstep weights
//! `s(t) = t * t * (3 - 2 * t)` applied to the fractional offsets
//! inside the cell.
//!
//! # Grid, winding, normals, UVs
//!
//! * Vertices: `(resolution + 1)²`, row-major by `z` row then `x`
//!   column. Vertex `(col, row)` sits at
//!   `x = (col / resolution - 0.5) * size`,
//!   `z = (row / resolution - 0.5) * size` (so the four corners are
//!   exactly `(±size/2, ±size/2)` — `col / resolution` is exactly
//!   `0.0`/`1.0` there and scaling by `size` and `0.5` is exact),
//!   `y = height_at(config, x, z)`.
//! * Indices: per cell with corners `a = (col, row)`,
//!   `b = (col + 1, row)`, `c = (col, row + 1)`,
//!   `d = (col + 1, row + 1)`, the two triangles are `(a, c, d)` and
//!   `(a, d, b)`. For a flat cell the face cross product
//!   `(v1 - v0) × (v2 - v0)` of `(a, c, d)` has
//!   `y = (c.z - a.z) * (d.x - a.x) > 0` (and likewise for
//!   `(a, d, b)`): viewed from `+Y` (with `-Z` up-screen) the
//!   triangles wind counter-clockwise and their geometric normals
//!   point up, per the right-hand rule. That positive-Y cross
//!   product is the authoritative convention here (asserted in
//!   tests from the emitted positions).
//! * Normals: per-vertex, accumulated from un-normalized face cross
//!   products (magnitude = twice the face area, so larger faces
//!   weigh more) in `f64`, added per triangle in index order, then
//!   normalized (in `f64`, cast to `f32`). A vertex whose accumulated
//!   vector has zero (or non-finite) length — only possible for
//!   degenerate zero-area faces, e.g. a `size` so small the grid
//!   steps underflow — gets the documented fallback normal
//!   `(0, 1, 0)`. Every heightfield face here has positive-Y cross
//!   product in exact arithmetic, so generated normals always have
//!   `ny > 0` (no overhangs in a heightfield).
//! * UVs: planar world mapping [`terrain_uv`],
//!   `((x / size) + 0.5, (z / size) + 0.5)`, parallel to positions
//!   (textures need UVs; the PBR path consumes them). Corners map
//!   to `(0, 0)` / `(1, 1)`.
//! * Bounds come from [`MeshData::compute_bounds`]; the mesh is
//!   named `"terrain"`, has `material: None`, and no skinning data.
//!
//! The generated mesh satisfies the renderer's `validate_mesh`
//! expectations (finite positions, non-empty normals parallel to
//! positions, index count a multiple of 3, every index in range),
//! so it draws directly through `render_mesh` / `render_meshes_*`.

use dabi_asset_types::MeshData;

use crate::RenderError;

/// Maximum `resolution` (segments per side) accepted by
/// [`generate_terrain`]: `(512 + 1)² = 263_169` vertices and
/// `512 * 512 * 6 = 1_572_864` indices at the cap. The cap keeps the
/// single-mesh v1 allocation bounded; chunked terrain is later work.
pub const MAX_TERRAIN_RESOLUTION: u32 = 512;

/// Maximum `octaves` accepted by [`generate_terrain`] (frequencies
/// `4 ..= 512` lattice cells across the terrain).
pub const MAX_TERRAIN_OCTAVES: u32 = 8;

/// Lattice cells across the terrain at octave 0 (see module docs).
const BASE_CELLS_ACROSS: f32 = 4.0;

/// Configuration for [`generate_terrain`] / [`height_at`].
///
/// All fields are public by design (v1 data bag, like
/// [`crate::Particle`]); [`generate_terrain`] validates them as
/// documented there. [`height_at`] performs no validation (it is the
/// pure sample function inside `generate_terrain`) — pass a valid
/// config (same rules) to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainConfig {
    /// World width/depth of the square terrain in meters (`x` and
    /// `z` both span `-size / 2 ..= size / 2`). Must be finite and
    /// `> 0.0`.
    pub size: f32,
    /// Segments per side (`resolution + 1` vertices per side). Must
    /// be in `1..=512` ([`MAX_TERRAIN_RESOLUTION`]).
    pub resolution: u32,
    /// Noise seed salt (any `u32`; `0` is a valid, distinct seed).
    pub seed: u32,
    /// Value-noise octaves. Must be in `1..=8`
    /// ([`MAX_TERRAIN_OCTAVES`]).
    pub octaves: u32,
    /// Center height in meters. Must be finite, and
    /// `base_height ± amplitude` must be finite (checked).
    pub base_height: f32,
    /// Half-range of heights around `base_height`. Must be finite
    /// and `>= 0.0` (`0.0` = perfectly flat at `base_height`).
    pub amplitude: f32,
}

impl Default for TerrainConfig {
    /// `size = 32`, `resolution = 32`, `seed = 1`, `octaves = 4`,
    /// `base_height = 0`, `amplitude = 4`.
    fn default() -> Self {
        Self {
            size: 32.0,
            resolution: 32,
            seed: 1,
            octaves: 4,
            base_height: 0.0,
            amplitude: 4.0,
        }
    }
}

/// Validates `config` for [`generate_terrain`] (see its docs for the
/// rules) and the checked vertex/index counts implied by the
/// resolution cap.
fn validate_terrain_config(config: &TerrainConfig) -> Result<(), RenderError> {
    if !config.size.is_finite() || config.size <= 0.0 {
        return Err(RenderError::InvalidMesh(
            "terrain size must be finite and > 0",
        ));
    }
    if config.resolution == 0 || config.resolution > MAX_TERRAIN_RESOLUTION {
        return Err(RenderError::InvalidMesh(
            "terrain resolution must be in 1..=512",
        ));
    }
    if config.octaves == 0 || config.octaves > MAX_TERRAIN_OCTAVES {
        return Err(RenderError::InvalidMesh("terrain octaves must be in 1..=8"));
    }
    if !config.amplitude.is_finite() || config.amplitude < 0.0 {
        return Err(RenderError::InvalidMesh(
            "terrain amplitude must be finite and >= 0",
        ));
    }
    if !config.base_height.is_finite() {
        return Err(RenderError::InvalidMesh(
            "terrain base_height must be finite",
        ));
    }
    // Heights lie within base_height ± amplitude; reject configs
    // whose extremes overflow f32 so every sampled height (and thus
    // every emitted position) is finite.
    if !(config.base_height + config.amplitude).is_finite()
        || !(config.base_height - config.amplitude).is_finite()
    {
        return Err(RenderError::InvalidMesh(
            "terrain base_height +/- amplitude must be finite",
        ));
    }
    // Checked counts (unreachable after the resolution cap, but
    // computed checked as documented rather than assumed).
    let verts_per_side = usize::try_from(config.resolution)
        .ok()
        .and_then(|r| r.checked_add(1))
        .ok_or(RenderError::InvalidMesh(
            "terrain vertex count overflows usize",
        ))?;
    verts_per_side
        .checked_mul(verts_per_side)
        .ok_or(RenderError::InvalidMesh(
            "terrain vertex count overflows usize",
        ))?;
    Ok(())
}

/// Seeded 2D lattice hash returning a value in `[0, 1)`.
///
/// Mixing (all wrapping `u32` arithmetic): start from
/// `seed + octave * 0x9E37_79B9`, xor in `ix * 0x27D4_EB2D` and
/// `iz * 0x1656_67B0` (lattice coordinates taken as their low/high
/// 32-bit patterns — negative coordinates wrap, so neighbouring
/// cells always hash differently except at a `2^32`-cell period),
/// then the classic Wang hash finalizer
/// (`h = (h ^ 0x3D) ^ (h >> 16); h += h << 3; h ^= h >> 4;
/// h *= 0x27D4_EB2D; h ^= h >> 15`). The result is the **top 24
/// bits** scaled by `2^-24`: every value is exactly representable in
/// `f32` (same scheme as the particle RNG's `next_f32`).
#[allow(clippy::cast_precision_loss)] // top 24 bits -> f32 is exact
#[allow(clippy::cast_possible_truncation)] // deliberate low-32-bit lattice patterns
fn hash2(ix: i64, iz: i64, seed: u32, octave: u32) -> f32 {
    let ux = ix.cast_unsigned();
    let uz = iz.cast_unsigned();
    let lat_x = (ux as u32) ^ ((ux >> 32) as u32);
    let lat_z = (uz as u32) ^ ((uz >> 32) as u32);
    let mut h = seed.wrapping_add(octave.wrapping_mul(0x9E37_79B9));
    h ^= lat_x.wrapping_mul(0x27D4_EB2D);
    h ^= lat_z.wrapping_mul(0x1656_67B0);
    h = (h ^ 0x3D) ^ (h >> 16);
    h = h.wrapping_add(h << 3);
    h ^= h >> 4;
    h = h.wrapping_mul(0x27D4_EB2D);
    h ^= h >> 15;
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// One octave of 2D value noise at lattice-space point `(px, pz)`:
/// bilinear interpolation of the four surrounding `hash2` corner
/// values with smoothstep weights `s(t) = t²(3 − 2t)` on the
/// fractional cell offsets. Result is in `[0, 1]` (a convex
/// combination of corner values in `[0, 1)`).
#[allow(clippy::cast_possible_truncation)] // f32->i64 `as` saturates; far-outside samples stay panic-free
fn value_noise(px: f32, pz: f32, seed: u32, octave: u32) -> f32 {
    // Lattice coords as i64: px/pz stay small for in-terrain samples
    // (<= 512 cells at the cap) but height_at may be sampled far
    // outside; saturating casts + wrapping hash stay panic-free.
    let cell_x = px.floor();
    let cell_z = pz.floor();
    let ix = cell_x as i64;
    let iz = cell_z as i64;
    let fx = px - cell_x;
    let fz = pz - cell_z;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sz = fz * fz * (3.0 - 2.0 * fz);
    let c00 = hash2(ix, iz, seed, octave);
    let c10 = hash2(ix.wrapping_add(1), iz, seed, octave);
    let c01 = hash2(ix, iz.wrapping_add(1), seed, octave);
    let c11 = hash2(ix.wrapping_add(1), iz.wrapping_add(1), seed, octave);
    let top = c00 + (c10 - c00) * sx;
    let bottom = c01 + (c11 - c01) * sx;
    top + (bottom - top) * sz
}

/// The shared pure height sample: the exact formula in the module
/// docs. Assumes a config that passes `validate_terrain_config`
/// (called by [`generate_terrain`] after validation, and by the
/// public [`height_at`]); for invalid configs the result is
/// unspecified (e.g. `size = 0` divides by zero) but never panics.
fn sample_height(config: &TerrainConfig, x: f32, z: f32) -> f32 {
    let nx = x / config.size + 0.5;
    let nz = z / config.size + 0.5;
    let mut freq = BASE_CELLS_ACROSS;
    let mut weight = 1.0_f32;
    let mut weighted_sum = 0.0_f32;
    let mut weight_total = 0.0_f32;
    for octave in 0..config.octaves {
        let n = value_noise(nx * freq, nz * freq, config.seed, octave);
        weighted_sum += n * weight;
        weight_total += weight;
        freq *= 2.0;
        weight *= 0.5;
    }
    let noise = weighted_sum / weight_total;
    config.base_height + (noise - 0.5) * 2.0 * config.amplitude
}

/// Terrain height at world `(x, z)` for `config` — the pure sample
/// function [`generate_terrain`] uses for every vertex, so gameplay
/// or physics code sampling this function gets exactly the mesh
/// heights (bit-for-bit at grid points). See the module docs for
/// the exact formula.
///
/// The config is **not** validated here (validation would cost the
/// caller an error channel on a hot pure function); pass a config
/// satisfying [`generate_terrain`]'s rules. Sampling outside
/// `-size/2 ..= size/2` continues the same noise formula (no
/// clamping). Heights lie in
/// `[base_height - amplitude, base_height + amplitude]`.
#[must_use]
pub fn height_at(config: &TerrainConfig, x: f32, z: f32) -> f32 {
    sample_height(config, x, z)
}

/// Planar world→UV mapping for terrain textures:
/// `[(x / size) + 0.5, (z / size) + 0.5]` (no clamping; points
/// outside the terrain square map outside `[0, 1]`). `size` must be
/// the finite `> 0` terrain size (as in [`TerrainConfig::size`]);
/// for other values the division result is unspecified.
/// [`generate_terrain`] fills each vertex's UV with this helper.
#[must_use]
pub fn terrain_uv(x: f32, z: f32, size: f32) -> [f32; 2] {
    [x / size + 0.5, z / size + 0.5]
}

/// Converts a vertex index to the `u32` index type, failing (rather
/// than truncating) if it does not fit — unreachable under the
/// resolution cap, kept checked as documented.
fn vertex_index(index: usize) -> Result<u32, RenderError> {
    u32::try_from(index).map_err(|_| RenderError::InvalidMesh("terrain vertex index overflows u32"))
}

/// Generates the single-mesh procedural terrain `MeshData` for
/// `config` (see the module docs for the exact noise formula, grid,
/// winding, normal, and UV conventions).
///
/// Validation (all failures are [`RenderError::InvalidMesh`] with a
/// static message, before any mesh is built):
///
/// * `size` finite and `> 0`;
/// * `resolution` in `1..=512` ([`MAX_TERRAIN_RESOLUTION`]; at the
///   cap the mesh has `(512 + 1)² = 263_169` vertices and
///   `1_572_864` indices — counts are computed with checked
///   arithmetic);
/// * `octaves` in `1..=8` ([`MAX_TERRAIN_OCTAVES`]);
/// * `amplitude` finite and `>= 0`;
/// * `base_height` finite and `base_height ± amplitude` finite
///   (so every height, hence every position, is finite).
///
/// The result is named `"terrain"`, carries computed unit normals
/// parallel to positions, planar UVs, bounds from
/// [`MeshData::compute_bounds`], `material: None`, and no skinning.
#[allow(clippy::cast_precision_loss)] // col/row <= 512: exact in f32
pub fn generate_terrain(config: &TerrainConfig) -> Result<MeshData, RenderError> {
    validate_terrain_config(config)?;
    let resolution = config.resolution;
    let verts_per_side = usize::try_from(resolution)
        .map_err(|_| RenderError::InvalidMesh("terrain vertex count overflows usize"))?
        + 1;
    let vertex_count =
        verts_per_side
            .checked_mul(verts_per_side)
            .ok_or(RenderError::InvalidMesh(
                "terrain vertex count overflows usize",
            ))?;
    let index_count = usize::try_from(resolution)
        .map_err(|_| RenderError::InvalidMesh("terrain index count overflows usize"))?
        .checked_mul(
            usize::try_from(resolution)
                .map_err(|_| RenderError::InvalidMesh("terrain index count overflows usize"))?,
        )
        .and_then(|cells| cells.checked_mul(6))
        .ok_or(RenderError::InvalidMesh(
            "terrain index count overflows usize",
        ))?;

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(vertex_count);
    for row in 0..=resolution {
        let z = (row as f32 / resolution as f32 - 0.5) * config.size;
        for col in 0..=resolution {
            let x = (col as f32 / resolution as f32 - 0.5) * config.size;
            let y = sample_height(config, x, z);
            positions.push([x, y, z]);
            uvs.push(terrain_uv(x, z, config.size));
        }
    }
    // Invariant guard: validation bounds heights to
    // base_height ± amplitude (both finite), but verify the emitted
    // positions anyway so a generated mesh can never carry a
    // non-finite component into a draw path.
    if positions.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
        return Err(RenderError::InvalidMesh("terrain positions must be finite"));
    }

    let mut indices: Vec<u32> = Vec::with_capacity(index_count);
    for row in 0..resolution {
        let row_base = usize::try_from(row)
            .map_err(|_| RenderError::InvalidMesh("terrain vertex count overflows usize"))?
            * verts_per_side;
        for col in 0..resolution {
            let col_usize = usize::try_from(col)
                .map_err(|_| RenderError::InvalidMesh("terrain vertex count overflows usize"))?;
            // a = (col, row), b = (col+1, row), c = (col, row+1),
            // d = (col+1, row+1); triangles (a, c, d) and (a, d, b)
            // wind counter-clockwise seen from +Y (positive-Y face
            // cross products; see module docs).
            let a = row_base + col_usize;
            let b = a + 1;
            let c = a + verts_per_side;
            let d = c + 1;
            indices.push(vertex_index(a)?);
            indices.push(vertex_index(c)?);
            indices.push(vertex_index(d)?);
            indices.push(vertex_index(a)?);
            indices.push(vertex_index(d)?);
            indices.push(vertex_index(b)?);
        }
    }

    let normals = compute_terrain_normals(&positions, &indices)?;

    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    Ok(MeshData {
        name: "terrain".to_owned(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs,
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    })
}

/// Area-weighted vertex normals for the generated grid: accumulate
/// the un-normalized (2 * area) face cross products in `f64`, in
/// index order, then normalize (in `f64`, cast to `f32`).
/// Zero-length accumulations (degenerate zero-area faces) fall
/// back to the documented `+Y` normal.
#[allow(clippy::cast_possible_truncation)] // normalized f64 -> f32 (values in [-1, 1])
fn compute_terrain_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<[f32; 3]>, RenderError> {
    let mut accumulators = vec![[0.0_f64; 3]; positions.len()];
    for triangle in indices.as_chunks::<3>().0 {
        let p0 = to_f64_array(positions[position_index(triangle[0])?]);
        let p1 = to_f64_array(positions[position_index(triangle[1])?]);
        let p2 = to_f64_array(positions[position_index(triangle[2])?]);
        let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let face = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &index in triangle {
            let acc = &mut accumulators[position_index(index)?];
            acc[0] += face[0];
            acc[1] += face[1];
            acc[2] += face[2];
        }
    }
    Ok(accumulators
        .iter()
        .map(|acc| {
            let len_sq = acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2];
            if len_sq > 0.0 && len_sq.is_finite() {
                let len = len_sq.sqrt();
                [
                    (acc[0] / len) as f32,
                    (acc[1] / len) as f32,
                    (acc[2] / len) as f32,
                ]
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect())
}

/// `u32` index -> `usize` position index (infallible on the
/// 32/64-bit targets this engine builds for; routed through
/// `try_from` so no unchecked cast is used).
fn position_index(index: u32) -> Result<usize, RenderError> {
    usize::try_from(index)
        .map_err(|_| RenderError::InvalidMesh("terrain vertex index overflows usize"))
}

/// Widens an `f32` position to `f64` exactly (normal accumulation).
fn to_f64_array(p: [f32; 3]) -> [f64; 3] {
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

#[cfg(test)]
mod tests {
    use super::{
        TerrainConfig, generate_terrain, hash2, height_at, sample_height, terrain_uv, value_noise,
    };
    use crate::RenderError;

    #[test]
    fn config_default_matches_documented_values() {
        let config = TerrainConfig::default();
        assert_eq!(config.size.to_bits(), 32.0_f32.to_bits());
        assert_eq!(config.resolution, 32);
        assert_eq!(config.seed, 1);
        assert_eq!(config.octaves, 4);
        assert_eq!(config.base_height.to_bits(), 0.0_f32.to_bits());
        assert_eq!(config.amplitude.to_bits(), 4.0_f32.to_bits());
    }

    #[test]
    fn hash2_is_deterministic_in_range_and_seed_sensitive() {
        for seed in [0_u32, 1, 42, u32::MAX] {
            for octave in 0..8_u32 {
                for ix in -3_i64..=3 {
                    for iz in -3_i64..=3 {
                        let a = hash2(ix, iz, seed, octave);
                        let b = hash2(ix, iz, seed, octave);
                        assert_eq!(a.to_bits(), b.to_bits());
                        assert!(
                            (0.0..1.0).contains(&a),
                            "hash2 out of [0,1): {a} at ({ix},{iz}) seed {seed} oct {octave}"
                        );
                    }
                }
            }
        }
        // Different seeds / octaves / cells must not all collide.
        let base = hash2(3, -2, 1, 0);
        assert_ne!(base.to_bits(), hash2(3, -2, 2, 0).to_bits());
        assert_ne!(base.to_bits(), hash2(3, -2, 1, 1).to_bits());
        assert_ne!(base.to_bits(), hash2(4, -2, 1, 0).to_bits());
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // tiny loop indices: exact in f32
    #[allow(clippy::cast_possible_truncation)] // lattice test points are exact integers
    fn value_noise_at_lattice_point_equals_corner_hash() {
        // At exact integer lattice coords the fractional offsets are
        // 0, so the result is the (x0, z0) corner value exactly.
        for &(px, pz) in &[(0.0_f32, 0.0_f32), (3.0, -2.0), (-5.0, 7.0), (12.0, 12.0)] {
            let expected = hash2(px as i64, pz as i64, 7, 2);
            let actual = value_noise(px, pz, 7, 2);
            assert_eq!(actual.to_bits(), expected.to_bits(), "at ({px},{pz})");
        }
        // Interior samples stay within the corner-value range.
        let mut samples = 0;
        for i in 0..8 {
            for j in 0..8 {
                let px = i as f32 * 0.37 + 0.11;
                let pz = j as f32 * 0.53 + 0.05;
                let n = value_noise(px, pz, 3, 0);
                assert!((0.0..=1.0).contains(&n), "value noise out of range: {n}");
                samples += 1;
            }
        }
        assert_eq!(samples, 64);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // tiny loop indices: exact in f32
    fn height_formula_bounds_and_flat_case() {
        let config = TerrainConfig {
            size: 16.0,
            resolution: 16,
            seed: 9,
            octaves: 6,
            base_height: 2.5,
            amplitude: 3.0,
        };
        for i in 0..=16 {
            for j in 0..=16 {
                let x = -8.0 + i as f32;
                let z = -8.0 + j as f32;
                let h = height_at(&config, x, z);
                assert!(
                    (-0.5..=5.5).contains(&h),
                    "height {h} outside [base-amp, base+amp] at ({x},{z})"
                );
                // Public height_at and the shared sample fn agree
                // bit-for-bit (this is what generate_terrain uses).
                assert_eq!(h.to_bits(), sample_height(&config, x, z).to_bits());
            }
        }
        let flat = TerrainConfig {
            amplitude: 0.0,
            base_height: -1.25,
            ..config
        };
        for &(x, z) in &[(0.0_f32, 0.0_f32), (-8.0, 8.0), (3.3, -2.2)] {
            assert_eq!(height_at(&flat, x, z), -1.25);
        }
    }

    #[test]
    fn terrain_uv_maps_square_corners_to_unit_corners() {
        assert_eq!(terrain_uv(-16.0, -16.0, 32.0), [0.0, 0.0]);
        assert_eq!(terrain_uv(16.0, 16.0, 32.0), [1.0, 1.0]);
        assert_eq!(terrain_uv(0.0, 0.0, 32.0), [0.5, 0.5]);
        assert_eq!(terrain_uv(-16.0, 16.0, 32.0), [0.0, 1.0]);
    }

    #[test]
    fn invalid_configs_are_rejected_with_invalid_mesh() {
        let base = TerrainConfig::default();
        let cases: [TerrainConfig; 10] = [
            TerrainConfig { size: 0.0, ..base },
            TerrainConfig { size: -1.0, ..base },
            TerrainConfig {
                size: f32::NAN,
                ..base
            },
            TerrainConfig {
                resolution: 0,
                ..base
            },
            TerrainConfig {
                resolution: 513,
                ..base
            },
            TerrainConfig { octaves: 0, ..base },
            TerrainConfig { octaves: 9, ..base },
            TerrainConfig {
                amplitude: f32::NAN,
                ..base
            },
            TerrainConfig {
                amplitude: -0.5,
                ..base
            },
            TerrainConfig {
                base_height: f32::INFINITY,
                ..base
            },
        ];
        for config in cases {
            assert!(
                matches!(generate_terrain(&config), Err(RenderError::InvalidMesh(_))),
                "expected InvalidMesh for {config:?}"
            );
        }
        // Boundary-valid configs at the caps generate fine.
        let minimal = TerrainConfig {
            resolution: 1,
            octaves: 1,
            ..base
        };
        let mesh = generate_terrain(&minimal).expect("minimal valid terrain");
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(mesh.indices.len(), 6);
    }
}
