//! Dabi Engine math (Tier 0): vectors, matrices, transforms, projections.
//!
//! # Coordinate convention
//!
//! Right-handed, Y-up, `-Z` forward, meters in 3D. 2D uses the XY plane,
//! counter-clockwise rotation about `+Z`, and explicit layering outside this
//! crate. Column vectors are used: a matrix acts on the left of a vector.
//!
//! The core vector/matrix/quaternion types are re-exported from `glam`
//! (version 0.34.3, pinned by the workspace) rather than wrapped, so their
//! layout and operations are exactly `glam`'s. Semantics relied on here were
//! verified against the `glam` 0.34.3 registry sources:
//!
//! * `Mat4::from_scale_rotation_translation(scale, rotation, translation)`
//!   builds `T * R * S` (scale first, then rotation, then translation) for
//!   column vectors (`src/f32/coresimd/mat4.rs`).
//! * `Mat4::to_scale_rotation_translation()` decomposes such a matrix into
//!   `(scale, rotation, translation)`, putting the determinant sign on
//!   `scale.x` (`src/f32/scalar/mat4.rs`).
//! * `camera::rh::proj::opengl::{perspective, orthographic}` expect RH Y-up
//!   view space (`-Z` forward) and produce OpenGL-style NDC: Y-up, `z` in
//!   `[-1, 1]` (`src/camera/rh/proj.rs`).
//! * `camera::model::look_at_quat` with forward axis `-Z` and up axis `+Y`
//!   returns a model rotation mapping `-Z` onto the eye-to-target direction
//!   (`src/camera/model.rs`, whose doc example asserts this). The RH *view*
//!   quaternion in `camera::rh::view` is the inverse rotation (world to view
//!   space) and must not be used directly as an object's orientation.
//!
//! # `Transform3` composition and inversion: shear limitation
//!
//! A translation/rotation/scale triple cannot represent every affine matrix:
//! composing or inverting transforms can introduce shear (non-orthogonal
//! linear-part columns), which no `(translation, rotation, scale)` triple
//! reproduces exactly. [`Transform3::compose`] and [`Transform3::inverse`]
//! therefore compute the exact matrix (`T * R * S` products / the matrix
//! inverse) and decompose it back to a triple with
//! `Mat4::to_scale_rotation_translation`. The result is exact whenever the
//! composed/inverted matrix has orthogonal linear-part columns — for example
//! uniform scale, no rotation, or rotation about an axis whose two
//! perpendicular scale components are equal — and the translation is exact in
//! all cases. Under shear the shear component is lost; callers needing exact
//! sheared transforms must keep the `Mat4` itself.

#![forbid(unsafe_code)]

/// Re-exported `glam` 3D vector (also the 2D case via `z = 0`). See the crate
/// docs for the coordinate convention.
pub use glam::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

/// Clamps `x` to the range `[0.0, 1.0]`.
#[inline]
#[must_use]
pub fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// Linear interpolation between `a` and `b` by `t`: `a + (b - a) * t`.
///
/// `t` is not clamped; values outside `[0.0, 1.0]` extrapolate. Use
/// [`clamp01`] on the parameter first if extrapolation is unwanted.
#[inline]
#[must_use]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Creates a right-handed perspective projection matrix.
///
/// `fov_y_radians` is the vertical field of view in `(0, π)`, `aspect` is
/// width/height, and `near`/`far` are positive distances in front of the
/// camera with `near < far`. Input is RH Y-up view space (`-Z` forward);
/// output is OpenGL-style NDC with Y-up and `z` in `[-1, 1]`: view-space
/// points at `-near` map to NDC `z = -1` and at `-far` to `z = +1`, with
/// clip `w = -z_view > 0` in front of the camera. This delegates to
/// `glam::camera::rh::proj::opengl::perspective` (glam 0.34.3), whose chosen
/// convention is OpenGL-style depth; `[-1, 1]` depth is also the range the
/// Phase 0 tests assert. Backends expecting `[0, 1]` depth (for example
/// WebGPU/DirectX) need a different matrix or a depth remap in the renderer.
#[inline]
#[must_use]
pub fn perspective_rh(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    glam::camera::rh::proj::opengl::perspective(fov_y_radians, aspect, near, far)
}

/// Creates a right-handed orthographic projection matrix.
///
/// Expects `left < right`, `bottom < top`, and `near < far` (positive view
/// distances). Input is RH Y-up view space (`-Z` forward); output is
/// OpenGL-style NDC with Y-up and `z` in `[-1, 1]`: `-near` maps to `z = -1`
/// and `-far` to `z = +1`. Delegates to
/// `glam::camera::rh::proj::opengl::orthographic` (glam 0.34.3); see
/// [`perspective_rh`] for the depth-range note.
#[inline]
#[must_use]
pub fn orthographic_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    glam::camera::rh::proj::opengl::orthographic(left, right, bottom, top, near, far)
}

/// A 3D affine transform stored as translation, rotation, and scale.
///
/// The matrix form is `T * R * S`: a point is scaled first, then rotated,
/// then translated. `rotation` is expected to be a unit quaternion.
/// `scale` components may be negative (mirroring) but composition and
/// inversion require them to be non-zero; see the crate-level shear note.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform3 {
    /// Translation applied last, in meters.
    pub translation: Vec3,
    /// Rotation applied after scaling, as a unit quaternion.
    pub rotation: Quat,
    /// Scale applied first, per axis.
    pub scale: Vec3,
}

impl Default for Transform3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform3 {
    /// The identity transform: zero translation, identity rotation, unit scale.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// A transform with only the given translation.
    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    /// A transform with only the given rotation.
    #[inline]
    #[must_use]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation,
            scale: Vec3::ONE,
        }
    }

    /// A transform with only the given scale.
    #[inline]
    #[must_use]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale,
        }
    }

    /// Builds a transform positioned at `eye` whose local `-Z` axis points
    /// from `eye` toward `target`, with unit scale. The local `+Y` axis maps
    /// onto the component of `up` orthogonal to the view direction.
    ///
    /// `up` must be normalized and not parallel to `target - eye`, and
    /// `eye != target` (the same preconditions `glam` documents for its
    /// camera constructors). This uses `glam::camera::model::look_at_quat`
    /// with forward axis `-Z`, i.e. a local-to-world model rotation, *not*
    /// the RH view rotation (world-to-view), whose `-Z` mapping is the
    /// inverse of what is wanted here.
    #[inline]
    #[must_use]
    pub fn looking_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let rotation = glam::camera::model::look_at_quat(eye, target, up, Vec3::NEG_Z, Vec3::Y);
        Self {
            translation: eye,
            rotation,
            scale: Vec3::ONE,
        }
    }

    /// The `T * R * S` matrix for this transform.
    #[inline]
    #[must_use]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Transforms a point: scale, then rotate, then translate.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        self.to_matrix().transform_point3(point)
    }

    /// Transforms a direction vector: scale, then rotate. Translation does
    /// not apply to vectors.
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, vector: Vec3) -> Vec3 {
        self.to_matrix().transform_vector3(vector)
    }

    /// Composes transforms as `self * other`: `other` is applied first, then
    /// `self`. In hierarchy terms `self` is the parent and `other` is the
    /// child, so `parent.compose(&child)` maps a child-local point to parent
    /// space. The composed matrix is decomposed back to a triple; see the
    /// crate-level shear limitation.
    #[inline]
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        Self::from_matrix(self.to_matrix() * other.to_matrix())
    }

    /// Inverts this transform.
    ///
    /// Every scale component must be non-zero (and finite), otherwise the
    /// transform is singular and the result is undefined. Computed as the
    /// inverse of [`Self::to_matrix`] decomposed back to a triple; exact
    /// whenever the inverse matrix has orthogonal linear-part columns (see
    /// the crate-level shear limitation).
    #[inline]
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self::from_matrix(self.to_matrix().inverse())
    }

    /// Splits an affine `T * R * S` matrix back into a triple using `glam`'s
    /// decomposition (the determinant sign goes on `scale.x`). The input must
    /// be an affine transform matrix with a non-singular linear part.
    fn from_matrix(matrix: Mat4) -> Self {
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Interpolates toward `other` by `t`: translation and scale lerp
    /// linearly, rotation slerps (shortest arc, via `Quat::slerp`). `t` is
    /// not clamped; `0.0` yields `self`, `1.0` yields `other`. Both rotations
    /// must be unit quaternions.
    #[inline]
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        Self {
            translation: self.translation.lerp(other.translation, t),
            rotation: self.rotation.slerp(other.rotation, t),
            scale: self.scale.lerp(other.scale, t),
        }
    }
}

/// A 2D affine transform in the XY plane: translation, rotation about `+Z`,
/// and scale. The matrix form is `T * R * S` (scale, then rotate, then
/// translate). `rotation` is in radians, counter-clockwise when viewed from
/// `+Z`, and is not normalized by composition (it may accumulate past `π`;
/// the sine/cosine used in the matrix are periodic regardless).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2 {
    /// Translation applied last.
    pub translation: Vec2,
    /// Rotation applied after scaling, in radians counter-clockwise.
    pub rotation: f32,
    /// Scale applied first, per axis.
    pub scale: Vec2,
}

impl Default for Transform2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform2 {
    /// The identity transform: zero translation, zero rotation, unit scale.
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        rotation: 0.0,
        scale: Vec2::ONE,
    };

    /// A transform with only the given translation.
    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec2) -> Self {
        Self {
            translation,
            rotation: 0.0,
            scale: Vec2::ONE,
        }
    }

    /// A transform with only the given rotation (radians, counter-clockwise).
    #[inline]
    #[must_use]
    pub const fn from_rotation(rotation: f32) -> Self {
        Self {
            translation: Vec2::ZERO,
            rotation,
            scale: Vec2::ONE,
        }
    }

    /// A transform with only the given scale.
    #[inline]
    #[must_use]
    pub const fn from_scale(scale: Vec2) -> Self {
        Self {
            translation: Vec2::ZERO,
            rotation: 0.0,
            scale,
        }
    }

    /// The `T * R * S` matrix for this transform, as a `Mat3` acting on
    /// homogeneous 2D points.
    #[inline]
    #[must_use]
    pub fn to_matrix(&self) -> Mat3 {
        Mat3::from_scale_angle_translation(self.scale, self.rotation, self.translation)
    }

    /// Transforms a point: scale, then rotate, then translate.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, point: Vec2) -> Vec2 {
        self.to_matrix().transform_point2(point)
    }

    /// Transforms a direction vector: scale, then rotate. Translation does
    /// not apply to vectors.
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, vector: Vec2) -> Vec2 {
        self.to_matrix().transform_vector2(vector)
    }

    /// Composes transforms as `self * other`: `other` is applied first, then
    /// `self` (parent composes child). Angles add and scales multiply
    /// component-wise; the translation is exact. Like the 3D case, the
    /// result is exact only when no shear is introduced (for example when
    /// the parent scale is uniform); sheared compositions cannot be
    /// represented by this triple and the shear is lost.
    #[inline]
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        // self.scale * other.translation, rotated by self.rotation, then
        // moved by self.translation. Mat3::from_angle rotates CCW about +Z.
        let rotated =
            Mat3::from_angle(self.rotation).transform_vector2(self.scale * other.translation);
        Self {
            translation: self.translation + rotated,
            rotation: self.rotation + other.rotation,
            scale: self.scale * other.scale,
        }
    }
}

/// An axis-aligned bounding box in 3D, stored as minimum and maximum corners.
///
/// A box is valid when `min <= max` on every axis (see [`Self::is_valid`]);
/// invalid boxes are representable and simply contain no points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb3 {
    /// The corner with the smallest coordinates.
    pub min: Vec3,
    /// The corner with the largest coordinates.
    pub max: Vec3,
}

impl Aabb3 {
    /// Creates a box from its minimum and maximum corners as given (no
    /// reordering; check [`Self::is_valid`] if the inputs are untrusted).
    #[inline]
    #[must_use]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Creates a box from a center and half-extents: `min = center -
    /// extents`, `max = center + extents`, per axis. For a valid box each
    /// component of `extents` must be `>= 0.0`.
    #[inline]
    #[must_use]
    pub fn from_center_extents(center: Vec3, extents: Vec3) -> Self {
        Self {
            min: center - extents,
            max: center + extents,
        }
    }

    /// True when `min <= max` on every axis.
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    /// The box center, `(min + max) / 2`.
    #[inline]
    #[must_use]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// The half-extents: distance from the center to each face, per axis.
    /// The full size per axis is [`Self::size`], i.e. `2.0 * extents()`.
    #[inline]
    #[must_use]
    pub fn extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    /// The full size per axis, `max - min`.
    #[inline]
    #[must_use]
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    /// True when `point` is inside the box, boundaries included.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
            && point.z >= self.min.z
            && point.z <= self.max.z
    }

    /// The smallest box containing both `self` and `other`.
    #[inline]
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    const EPS: f32 = 1e-5;

    fn assert_vec3_near(actual: Vec3, expected: Vec3, eps: f32, what: &str) {
        let diff = (actual - expected).length();
        assert!(
            diff <= eps,
            "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
        );
    }

    fn assert_vec2_near(actual: Vec2, expected: Vec2, eps: f32, what: &str) {
        let diff = (actual - expected).length();
        assert!(
            diff <= eps,
            "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
        );
    }

    fn assert_f32_near(actual: f32, expected: f32, eps: f32, what: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= eps,
            "{what}: actual {actual}, expected {expected}, |diff| {diff} > {eps}"
        );
    }

    #[test]
    fn transform3_trs_order_is_scale_then_rotate_then_translate() {
        // Manually computed: point (1,1,1) --scale (2,3,4)--> (2,3,4)
        // --rotate +90deg about Z, (x,y) -> (-y,x)--> (-3,2,4)
        // --translate (5,-2,7)--> (2,0,11).
        let transform = Transform3 {
            translation: Vec3::new(5.0, -2.0, 7.0),
            rotation: Quat::from_axis_angle(Vec3::Z, FRAC_PI_2),
            scale: Vec3::new(2.0, 3.0, 4.0),
        };
        let expected = Vec3::new(2.0, 0.0, 11.0);
        assert_vec3_near(
            transform.transform_point(Vec3::ONE),
            expected,
            EPS,
            "transform_point T*R*S order",
        );
        assert_vec3_near(
            transform.to_matrix().transform_point3(Vec3::ONE),
            expected,
            EPS,
            "to_matrix T*R*S order",
        );
    }

    #[test]
    fn transform3_vector_ignores_translation() {
        // (1,0,0) --scale (2,3,4)--> (2,0,0) --rotZ90--> (0,2,0); no translation.
        let transform = Transform3 {
            translation: Vec3::new(5.0, -2.0, 7.0),
            rotation: Quat::from_axis_angle(Vec3::Z, FRAC_PI_2),
            scale: Vec3::new(2.0, 3.0, 4.0),
        };
        assert_vec3_near(
            transform.transform_vector(Vec3::X),
            Vec3::new(0.0, 2.0, 0.0),
            EPS,
            "transform_vector",
        );
    }

    #[test]
    fn transform3_compose_matches_sequential_application() {
        // Uniform parent scale: exact composition (no shear), per crate docs.
        let parent = Transform3 {
            translation: Vec3::new(1.0, -2.0, 0.5),
            rotation: Quat::from_axis_angle(Vec3::Y, 0.5),
            scale: Vec3::splat(2.0),
        };
        let child = Transform3 {
            translation: Vec3::new(0.5, 1.0, -1.0),
            rotation: Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), -0.4),
            scale: Vec3::new(1.5, 0.75, 2.0),
        };
        let point = Vec3::new(0.3, -1.2, 2.5);
        let sequential = parent.transform_point(child.transform_point(point));
        let composed = parent.compose(&child);
        assert_vec3_near(
            composed.transform_point(point),
            sequential,
            EPS,
            "compose == sequential application",
        );
        assert_vec3_near(
            composed.to_matrix().transform_point3(point),
            (parent.to_matrix() * child.to_matrix()).transform_point3(point),
            EPS,
            "compose matrix == parent_matrix * child_matrix",
        );
    }

    #[test]
    fn transform3_inverse_roundtrips_points() {
        // Cases stated in the crate docs as exact: uniform scale, and a
        // rotation whose perpendicular scale components are equal (so the
        // scale commutes with the rotation), and non-uniform scale with no
        // rotation.
        let cases = [
            Transform3 {
                translation: Vec3::new(1.0, 2.0, 3.0),
                rotation: Quat::from_axis_angle(Vec3::Y, 0.6),
                scale: Vec3::splat(2.0),
            },
            Transform3 {
                translation: Vec3::new(-1.0, 0.5, 2.0),
                rotation: Quat::from_axis_angle(Vec3::X, -0.4),
                scale: Vec3::new(0.5, 2.0, 2.0),
            },
            Transform3 {
                translation: Vec3::new(1.0, 2.0, 3.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(2.0, 3.0, 0.5),
            },
        ];
        let point = Vec3::new(0.3, -1.2, 2.5);
        for transform in &cases {
            let roundtrip = transform
                .inverse()
                .transform_point(transform.transform_point(point));
            assert_vec3_near(roundtrip, point, EPS, "inverse roundtrip");
        }
    }

    #[test]
    fn transform3_looking_at_points_negative_z_toward_target() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let target = Vec3::new(-2.0, 0.5, 1.0);
        let transform = Transform3::looking_at(eye, target, Vec3::Y);
        let forward = transform.rotation * Vec3::NEG_Z;
        assert_vec3_near(
            forward,
            (target - eye).normalize(),
            EPS,
            "looking_at rotation * -Z == normalize(target - eye)",
        );
        // Documented placement: at the eye, unit scale.
        assert_vec3_near(
            transform.translation,
            eye,
            EPS,
            "looking_at translation == eye",
        );
        assert_vec3_near(transform.scale, Vec3::ONE, EPS, "looking_at scale == ONE");

        // Straight ahead down -Z is the identity rotation.
        let straight = Transform3::looking_at(Vec3::ZERO, Vec3::new(0.0, 0.0, -5.0), Vec3::Y);
        assert_vec3_near(
            straight.rotation * Vec3::NEG_Z,
            Vec3::NEG_Z,
            EPS,
            "looking_at straight -Z",
        );
        assert_vec3_near(
            straight.rotation * Vec3::Y,
            Vec3::Y,
            EPS,
            "looking_at keeps +Y up",
        );
    }

    #[test]
    fn transform3_lerp_endpoints_and_slerp_midpoint() {
        let from = Transform3::IDENTITY;
        let to = Transform3 {
            translation: Vec3::new(2.0, 4.0, 6.0),
            rotation: Quat::from_axis_angle(Vec3::Y, FRAC_PI_2),
            scale: Vec3::splat(3.0),
        };
        let point = Vec3::new(0.25, -0.5, 1.0);
        assert_vec3_near(
            from.lerp(&to, 0.0).transform_point(point),
            from.transform_point(point),
            EPS,
            "lerp t=0",
        );
        assert_vec3_near(
            from.lerp(&to, 1.0).transform_point(point),
            to.transform_point(point),
            EPS,
            "lerp t=1",
        );

        let middle = from.lerp(&to, 0.5);
        assert_vec3_near(
            middle.translation,
            Vec3::new(1.0, 2.0, 3.0),
            EPS,
            "lerp midpoint translation",
        );
        assert_vec3_near(middle.scale, Vec3::splat(2.0), EPS, "lerp midpoint scale");
        // Slerp halfway to a +90deg Y rotation is +45deg about Y, mapping
        // -Z to (-sin45, 0, -cos45).
        let half = core::f32::consts::FRAC_PI_4;
        assert_vec3_near(
            middle.rotation * Vec3::NEG_Z,
            Vec3::new(-half.sin(), 0.0, -half.cos()),
            EPS,
            "lerp midpoint rotation (slerp)",
        );
    }

    #[test]
    fn transform3_constructors_and_identity() {
        assert_vec3_near(
            Transform3::IDENTITY.transform_point(Vec3::new(1.0, 2.0, 3.0)),
            Vec3::new(1.0, 2.0, 3.0),
            EPS,
            "IDENTITY point",
        );
        assert_vec3_near(
            Transform3::from_translation(Vec3::new(1.0, 0.0, -1.0))
                .transform_point(Vec3::new(1.0, 1.0, 1.0)),
            Vec3::new(2.0, 1.0, 0.0),
            EPS,
            "from_translation",
        );
        assert_vec3_near(
            Transform3::from_scale(Vec3::new(2.0, 3.0, 4.0)).transform_point(Vec3::ONE),
            Vec3::new(2.0, 3.0, 4.0),
            EPS,
            "from_scale",
        );
        assert_vec3_near(
            Transform3::from_rotation(Quat::from_axis_angle(Vec3::Z, FRAC_PI_2))
                .transform_point(Vec3::X),
            Vec3::Y,
            EPS,
            "from_rotation",
        );
        assert_vec3_near(
            Transform3::default().transform_point(Vec3::new(-1.0, 5.0, 0.5)),
            Vec3::new(-1.0, 5.0, 0.5),
            EPS,
            "Default == IDENTITY",
        );
    }

    #[test]
    fn perspective_rh_projects_front_point_into_ndc() {
        // OpenGL-style RH convention (see perspective_rh docs): NDC z in
        // [-1, 1], clip w = -z_view > 0 in front of the camera.
        let projection = perspective_rh(FRAC_PI_2, 1.0, 0.1, 100.0);
        let clip = projection * Vec4::new(0.0, 0.0, -5.0, 1.0);
        assert!(
            clip.w > 0.0,
            "clip w must be positive in front, got {}",
            clip.w
        );
        let ndc = clip.truncate() / clip.w;
        assert_f32_near(ndc.x, 0.0, EPS, "perspective ndc x at centre");
        assert_f32_near(ndc.y, 0.0, EPS, "perspective ndc y at centre");
        assert!(
            (-1.0..=1.0).contains(&ndc.z),
            "perspective ndc z must be in [-1, 1], got {}",
            ndc.z
        );

        // Endpoints pin the convention: -near -> -1, -far -> +1.
        let near_clip = projection * Vec4::new(0.0, 0.0, -0.1, 1.0);
        assert_f32_near(
            near_clip.z / near_clip.w,
            -1.0,
            1e-4,
            "perspective near plane maps to ndc z = -1",
        );
        let far_clip = projection * Vec4::new(0.0, 0.0, -100.0, 1.0);
        assert_f32_near(
            far_clip.z / far_clip.w,
            1.0,
            1e-4,
            "perspective far plane maps to ndc z = +1",
        );
    }

    #[test]
    fn orthographic_rh_maps_bounds_to_ndc() {
        let projection = orthographic_rh(-2.0, 2.0, -1.0, 1.0, 0.1, 100.0);
        let to_ndc = |p: Vec3| {
            let clip = projection * p.extend(1.0);
            clip.truncate() / clip.w
        };
        assert_vec3_near(
            to_ndc(Vec3::new(-2.0, -1.0, -0.1)),
            Vec3::new(-1.0, -1.0, -1.0),
            1e-4,
            "orthographic min corner at near",
        );
        assert_vec3_near(
            to_ndc(Vec3::new(2.0, 1.0, -100.0)),
            Vec3::new(1.0, 1.0, 1.0),
            1e-4,
            "orthographic max corner at far",
        );
        assert_vec3_near(
            to_ndc(Vec3::new(0.0, 0.0, -50.05)),
            Vec3::ZERO,
            1e-4,
            "orthographic centre",
        );
    }

    #[test]
    fn transform2_rotation_90_maps_x_to_y() {
        let transform = Transform2 {
            translation: Vec2::ZERO,
            rotation: FRAC_PI_2,
            scale: Vec2::ONE,
        };
        assert_vec2_near(
            transform.transform_point(Vec2::X),
            Vec2::Y,
            EPS,
            "rotZ90 maps +X to +Y (CCW)",
        );
        assert_vec2_near(
            transform.transform_point(Vec2::Y),
            -Vec2::X,
            EPS,
            "rotZ90 maps +Y to -X",
        );
        assert_vec2_near(
            transform.to_matrix().transform_point2(Vec2::X),
            Vec2::Y,
            EPS,
            "to_matrix rotZ90",
        );
    }

    #[test]
    fn transform2_trs_order_and_compose() {
        // (1,1) --scale (2,1)--> (2,1) --rotZ90--> (-1,2) --translate (10,0)--> (9,2).
        let transform = Transform2 {
            translation: Vec2::new(10.0, 0.0),
            rotation: FRAC_PI_2,
            scale: Vec2::new(2.0, 1.0),
        };
        assert_vec2_near(
            transform.transform_point(Vec2::ONE),
            Vec2::new(9.0, 2.0),
            EPS,
            "Transform2 T*R*S order",
        );
        assert_vec2_near(
            transform.transform_vector(Vec2::X),
            Vec2::new(0.0, 2.0),
            EPS,
            "Transform2 vector ignores translation",
        );

        // Uniform parent scale: exact composition (no shear).
        let parent = Transform2 {
            translation: Vec2::new(3.0, 4.0),
            rotation: 0.25,
            scale: Vec2::splat(2.0),
        };
        let child = Transform2 {
            translation: Vec2::new(0.5, -1.0),
            rotation: FRAC_PI_2,
            scale: Vec2::new(1.5, 0.5),
        };
        let point = Vec2::new(0.3, 2.0);
        assert_vec2_near(
            parent.compose(&child).transform_point(point),
            parent.transform_point(child.transform_point(point)),
            EPS,
            "Transform2 compose == sequential",
        );
        assert_vec2_near(
            Transform2::IDENTITY.transform_point(point),
            point,
            EPS,
            "Transform2 IDENTITY",
        );
        assert_vec2_near(
            Transform2::from_scale(Vec2::new(2.0, 3.0)).transform_point(Vec2::ONE),
            Vec2::new(2.0, 3.0),
            EPS,
            "Transform2 from_scale",
        );
    }

    #[test]
    fn aabb3_contains_union_and_validity() {
        let a = Aabb3::new(Vec3::new(-1.0, -2.0, -3.0), Vec3::new(2.0, 0.0, 5.0));
        assert!(a.is_valid(), "a must be valid");
        assert!(a.contains_point(a.center()), "center inside");
        assert!(a.contains_point(a.min), "min corner included");
        assert!(a.contains_point(a.max), "max corner included");
        assert!(
            a.contains_point(Vec3::new(2.0, -2.0, 5.0)),
            "mixed corner included"
        );
        assert!(
            !a.contains_point(Vec3::new(2.1, 0.0, 0.0)),
            "outside +x excluded"
        );
        assert!(
            !a.contains_point(Vec3::new(0.0, 0.0, -3.1)),
            "outside -z excluded"
        );

        let b = Aabb3::new(Vec3::new(0.0, -5.0, 4.0), Vec3::new(3.0, 1.0, 6.0));
        let union = a.union(&b);
        assert_vec3_near(union.min, Vec3::new(-1.0, -5.0, -3.0), EPS, "union min");
        assert_vec3_near(union.max, Vec3::new(3.0, 1.0, 6.0), EPS, "union max");
        assert!(union.contains_point(a.center()), "union contains a");
        assert!(union.contains_point(b.center()), "union contains b");

        let invalid = Aabb3::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
        assert!(!invalid.is_valid(), "min > max on x must be invalid");
        assert!(
            !invalid.contains_point(Vec3::new(0.5, 0.0, 0.0)),
            "invalid box contains nothing usable"
        );
    }

    #[test]
    fn aabb3_center_extents_size_and_from_center_extents() {
        // Half-extents convention, documented on from_center_extents/extents.
        let aabb = Aabb3::from_center_extents(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 2.0, 1.0));
        assert_vec3_near(
            aabb.min,
            Vec3::new(0.5, 0.0, 2.0),
            EPS,
            "from_center_extents min",
        );
        assert_vec3_near(
            aabb.max,
            Vec3::new(1.5, 4.0, 4.0),
            EPS,
            "from_center_extents max",
        );
        assert_vec3_near(
            aabb.center(),
            Vec3::new(1.0, 2.0, 3.0),
            EPS,
            "center roundtrip",
        );
        assert_vec3_near(
            aabb.extents(),
            Vec3::new(0.5, 2.0, 1.0),
            EPS,
            "extents are half-extents",
        );
        assert_vec3_near(
            aabb.size(),
            Vec3::new(1.0, 4.0, 2.0),
            EPS,
            "size == 2 * extents",
        );

        let roundtrip = Aabb3::from_center_extents(aabb.center(), aabb.extents());
        assert_vec3_near(roundtrip.min, aabb.min, EPS, "center/extents roundtrip min");
        assert_vec3_near(roundtrip.max, aabb.max, EPS, "center/extents roundtrip max");
    }

    #[test]
    fn clamp01_and_scalar_lerp() {
        assert_f32_near(clamp01(-0.5), 0.0, EPS, "clamp01 below");
        assert_f32_near(clamp01(0.25), 0.25, EPS, "clamp01 inside");
        assert_f32_near(clamp01(2.0), 1.0, EPS, "clamp01 above");
        assert_f32_near(lerp(2.0, 4.0, 0.25), 2.5, EPS, "lerp quarter");
        assert_f32_near(lerp(0.0, 10.0, 0.0), 0.0, EPS, "lerp t=0");
        assert_f32_near(lerp(0.0, 10.0, 1.0), 10.0, EPS, "lerp t=1");
        // Documented: t is not clamped, so this extrapolates.
        assert_f32_near(lerp(0.0, 10.0, 1.5), 15.0, EPS, "lerp extrapolates");
    }
}
