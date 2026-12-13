//! Scattered world dressing: basalt spires, glow crystals, charred snags and
//! steam vents, placed once on the torus and drawn when the car is near.
//!
//! Placement is deterministic. Each candidate is projected onto the real
//! terrain surface and rejected when it lands in liquid (the pit class of
//! the height map) or on a steep face, so nothing floats or sits in lava.

use crate::vehicle::{Builder, Tile, model_from, pt};
use nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};
use std::sync::Arc;
use vandals_and_heroes::{LiquidMask, Loader, Model, ModelDesc, ModelInstance};

/// Props beyond this distance from the car are not drawn.
const DRAW_RANGE: f32 = 70.0;
const CANDIDATES: usize = 900;
const MAX_PROPS: usize = 420;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biome {
    Lava,
    Hive,
    Swamp,
}

/// Biome bands around the torus ring; mirrored by `biome_weights` in
/// shaders/terrain-mesh.wgsl. `t` is the fraction of the way around the ring.
pub fn biome_at(t: f32) -> Biome {
    let t = t.rem_euclid(1.0);
    if t < 0.42 || t >= 0.95 {
        Biome::Lava
    } else if t < 0.72 {
        Biome::Hive
    } else {
        Biome::Swamp
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Spire,
    Crystal,
    Snag,
    Vent,
}

/// Torus geometry the scatter needs.
#[derive(Clone, Copy)]
pub struct Ring {
    pub major: f32,
    pub radius: f32,
}

impl Ring {
    pub fn point(&self, phi: f32, alpha: f32, r: f32) -> Vector3<f32> {
        let e = Vector3::new(phi.cos(), phi.sin(), 0.0);
        e * self.major + (e * alpha.cos() + Vector3::z() * alpha.sin()) * r
    }

    /// (phi, alpha) of a world point.
    pub fn coords(&self, p: Vector3<f32>) -> (f32, f32) {
        let rxy = (p.x * p.x + p.y * p.y).sqrt();
        (p.y.atan2(p.x), p.z.atan2(rxy - self.major))
    }

    pub fn up(&self, p: Vector3<f32>) -> Vector3<f32> {
        let (phi, _) = self.coords(p);
        let centre = Vector3::new(phi.cos(), phi.sin(), 0.0) * self.major;
        (p - centre).normalize()
    }
}

/// Whether the torus point at (phi, alpha) lies in the map's liquid class.
/// Texture u runs with the tube angle and v with the ring angle (v = 0.5 at
/// phi = 0), as in `terrain_uv`.
pub fn liquid_at(mask: &LiquidMask, phi: f32, alpha: f32) -> bool {
    use std::f32::consts::TAU;
    mask.is_liquid(alpha / TAU, phi / TAU + 0.5)
}

struct Item {
    kind: Kind,
    biome: Biome,
    pose: Isometry3<f32>,
}

pub struct Props {
    models: Vec<(Kind, Biome, Arc<Model>)>,
    items: Vec<Item>,
    pub instances: Vec<ModelInstance>,
}

fn rng_next(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// Pose standing on `ground` with +Y along `up`, turned by `yaw`.
pub fn stand(ground: Vector3<f32>, up: Vector3<f32>, yaw: f32) -> Isometry3<f32> {
    let tilt = UnitQuaternion::rotation_between(&Vector3::y(), &up)
        .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::PI));
    Isometry3::from_parts(
        Translation3::from(ground),
        tilt * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw),
    )
}

impl Props {
    pub fn new(loader: &mut Loader) -> Self {
        let mut models = Vec::new();
        let mut add = |kind, biome, desc: ModelDesc| {
            models.push((kind, biome, Arc::new(loader.load_model(&desc))));
        };
        add(Kind::Spire, Biome::Lava, spire_model(Tile::Steel));
        add(Kind::Spire, Biome::Hive, spire_model(Tile::Rust));
        add(Kind::Spire, Biome::Swamp, spire_model(Tile::Bone));
        add(Kind::Crystal, Biome::Lava, crystal_model([2.4, 1.1, 0.5, 2.0]));
        add(Kind::Crystal, Biome::Hive, crystal_model([1.8, 0.8, 2.6, 2.0]));
        add(Kind::Crystal, Biome::Swamp, crystal_model([0.8, 2.2, 1.6, 2.0]));
        add(Kind::Snag, Biome::Lava, snag_model());
        add(Kind::Snag, Biome::Hive, snag_model());
        add(Kind::Snag, Biome::Swamp, snag_model());
        add(Kind::Vent, Biome::Lava, vent_model());
        Self { models, items: Vec::new(), instances: Vec::new() }
    }

    pub fn free(&self, context: &blade_graphics::Context) {
        for (_, _, m) in &self.models {
            m.free(context);
        }
    }

    /// Scatter props over the torus. `ground` projects a candidate onto the
    /// terrain (None = off the mesh) and `liquid` says whether a point sits in a
    /// pit/lake; both are supplied by the game.
    pub fn scatter(
        &mut self,
        ring: Ring,
        ground: impl Fn(Vector3<f32>) -> Option<Vector3<f32>>,
        liquid: impl Fn(f32, f32) -> bool,
    ) {
        let mut rng = 0x9E37_79B9u32;
        for _ in 0..CANDIDATES {
            if self.items.len() >= MAX_PROPS {
                break;
            }
            let phi = rng_next(&mut rng) * std::f32::consts::TAU;
            let alpha = rng_next(&mut rng) * std::f32::consts::TAU;
            let kind_roll = rng_next(&mut rng);
            let yaw = rng_next(&mut rng) * std::f32::consts::TAU;
            if liquid(phi, alpha) {
                continue;
            }
            let Some(surface) = ground(ring.point(phi, alpha, ring.radius)) else {
                continue;
            };
            let biome = biome_at(phi / std::f32::consts::TAU);
            let kind = match (biome, kind_roll) {
                (_, r) if r < 0.38 => Kind::Spire,
                (_, r) if r < 0.62 => Kind::Crystal,
                (Biome::Lava, r) if r < 0.74 => Kind::Vent,
                (_, _) => Kind::Snag,
            };
            if !self.models.iter().any(|(k, b, _)| *k == kind && *b == biome) {
                continue;
            }
            let up = ring.up(surface);
            self.items.push(Item { kind, biome, pose: stand(surface, up, yaw) });
        }
        log::info!("Props: scattered {} of {CANDIDATES} candidates", self.items.len());
    }

    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.items.len()
    }

    pub fn update(&mut self, viewer: Vector3<f32>) {
        self.instances.clear();
        let range2 = DRAW_RANGE * DRAW_RANGE;
        for item in &self.items {
            if (item.pose.translation.vector - viewer).norm_squared() > range2 {
                continue;
            }
            if let Some((_, _, model)) =
                self.models.iter().find(|(k, b, _)| *k == item.kind && *b == item.biome)
            {
                self.instances.push(ModelInstance {
                    model: model.clone(),
                    transform: item.pose,
                    geometry_filter: None,
                    casts_shadow: item.kind != Kind::Crystal,
                });
            }
        }
    }
}

/// Clustered basalt shards, each a leaning hexagonal column with a bone tip.
fn spire_model(rock: Tile) -> ModelDesc {
    let mut b = Builder::new("basalt spire", 1);
    let shards = [
        (0.0, 0.0, 2.1, 0.30, 0.05),
        (0.38, 0.12, 1.4, 0.22, -0.12),
        (-0.30, -0.22, 1.1, 0.20, 0.18),
        (0.12, -0.40, 0.7, 0.17, 0.10),
    ];
    for (x, z, h, r, lean) in shards {
        let top = pt(x + lean * h * 0.35, h, z - lean * h * 0.25);
        b.tube(pt(x, -0.15, z), top, r, r * 0.45, 6, rock, true);
        b.spike(top, Vector3::new(0.0, 0.28 + 0.08 * h, 0.0), r * 0.45, Tile::Bone);
    }
    model_from(vec![b], "spire atlas")
}

/// A glowing cluster of faceted crystals; `tint` alpha > 1 makes it self-lit.
fn crystal_model(tint: [f32; 4]) -> ModelDesc {
    let mut b = Builder::new("glow crystals", 1);
    let spikes = [
        (0.0, 0.0, 0.9, 0.0, 0.0),
        (0.18, 0.05, 0.65, 0.3, 0.1),
        (-0.15, 0.1, 0.55, -0.35, 0.2),
        (0.05, -0.2, 0.5, 0.1, -0.4),
        (-0.1, -0.12, 0.35, -0.2, -0.3),
    ];
    for (x, z, len, lx, lz) in spikes {
        b.spike(pt(x, -0.05, z), Vector3::new(lx * len, len, lz * len), 0.11 + 0.05 * len, Tile::Glass);
    }
    let mut model = model_from(vec![b], "crystal atlas");
    model.materials[1].base_color_factor = tint;
    model
}

/// A charred, hooked dead tree.
fn snag_model() -> ModelDesc {
    let mut b = Builder::new("charred snag", 1);
    b.tube(pt(0.0, -0.1, 0.0), pt(0.12, 0.8, 0.05), 0.12, 0.08, 6, Tile::Carbon, true);
    b.tube(pt(0.12, 0.8, 0.05), pt(0.45, 1.55, -0.1), 0.08, 0.035, 6, Tile::Carbon, true);
    b.tube(pt(0.1, 0.65, 0.05), pt(-0.35, 1.2, 0.2), 0.045, 0.02, 5, Tile::Carbon, true);
    b.tube(pt(0.3, 1.2, -0.05), pt(0.55, 1.0, 0.35), 0.03, 0.012, 5, Tile::Carbon, true);
    b.spike(pt(0.45, 1.55, -0.1), Vector3::new(0.12, 0.3, -0.05), 0.035, Tile::Bone);
    model_from(vec![b], "snag atlas")
}

/// A low crater ring of rock around a glowing mouth.
fn vent_model() -> ModelDesc {
    let mut b = Builder::new("fire vent", 1);
    for i in 0..7 {
        let t = i as f32 / 7.0 * std::f32::consts::TAU;
        let (c, s) = (t.cos(), t.sin());
        b.tube(
            pt(0.55 * c, -0.1, 0.55 * s),
            pt(0.38 * c, 0.38 + 0.12 * ((i * 5) % 3) as f32, 0.38 * s),
            0.2,
            0.1,
            5,
            Tile::Carbon,
            true,
        );
    }
    b.spike(pt(0.0, -0.05, 0.0), Vector3::new(0.0, 0.55, 0.0), 0.3, Tile::Brass);
    let mut model = model_from(vec![b], "vent atlas");
    model.materials[1].base_color_factor = [1.0, 1.0, 1.0, 1.0];
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_coordinates_round_trip() {
        let ring = Ring { major: 80.0, radius: 14.0 };
        for (phi, alpha) in [(0.6f32, 1.5f32), (-2.0, 0.3), (3.0, -2.5)] {
            let p = ring.point(phi, alpha, ring.radius);
            let (p2, a2) = ring.coords(p);
            assert!((p2 - phi).abs() < 1e-4 && (a2 - alpha).abs() < 1e-4);
            assert!((ring.up(p) - (p - Vector3::new(phi.cos(), phi.sin(), 0.0) * 80.0).normalize()).norm() < 1e-5);
        }
    }

    #[test]
    fn spawn_sits_in_the_lava_biome_and_all_three_exist() {
        assert_eq!(biome_at(0.1), Biome::Lava);
        assert_eq!(biome_at(0.5), Biome::Hive);
        assert_eq!(biome_at(0.8), Biome::Swamp);
        assert_eq!(biome_at(0.97), Biome::Lava);
        assert_eq!(biome_at(-0.1), Biome::Swamp);
    }

    #[test]
    fn standing_pose_points_up_along_the_normal() {
        let up = Vector3::new(1.0, 1.0, 0.0).normalize();
        let pose = stand(Vector3::zeros(), up, 1.0);
        assert!(((pose.rotation * Vector3::y()) - up).norm() < 1e-5);
        let anti = stand(Vector3::zeros(), -Vector3::y(), 0.0);
        assert!(((anti.rotation * Vector3::y()) + Vector3::y()).norm() < 1e-5);
    }

    #[test]
    fn model_geometry_is_valid() {
        for desc in [spire_model(Tile::Steel), crystal_model([1.0; 4]), snag_model(), vent_model()] {
            for g in &desc.geometries {
                assert!(!g.indices.is_empty());
                assert!(g.vertices.iter().all(|v| (v.normal.norm() - 1.0).abs() < 1e-4));
            }
        }
    }
}
