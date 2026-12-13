//! Visual-only atmosphere: embers drifting up from the lava fields and
//! smoke puffs trailing the hero's exhaust stacks.
//!
//! Nothing here touches physics. Particles live in world space near the
//! car, are respawned around it as it drives, and are drawn as tiny flat
//! shaded polyhedra. A `ModelInstance` carries no scale, so growth and fade are
//! done by swapping between a few pre-sized meshes over a particle's life.
//! Embers use the shader's emissive convention (base colour alpha > 1).

use blade_graphics as gpu;
use nalgebra::{Isometry3, Matrix4, Point2, Point3, Translation3, UnitQuaternion, Vector3};
use std::sync::Arc;
use vandals_and_heroes::{GeometryDesc, Loader, MaterialDesc, Model, ModelDesc, ModelInstance, VertexDesc};

const EMBER_COUNT: usize = 120;
const SMOKE_COUNT: usize = 56;
/// Embers live in a disc this wide around the car, and a few metres tall.
const FIELD_RADIUS: f32 = 24.0;
const FIELD_HEIGHT: f32 = 5.0;
/// Radii of the pre-sized meshes, small to large.
const EMBER_SIZES: [f32; 3] = [0.024, 0.040, 0.060];
const SMOKE_SIZES: [f32; 4] = [0.04, 0.07, 0.10, 0.13];
/// Sideways wind, m/s along the surface.
const WIND: f32 = 0.9;

#[derive(Clone, Copy, Default)]
struct Particle {
    pos: Vector3<f32>,
    vel: Vector3<f32>,
    age: f32,
    life: f32,
}

impl Particle {
    fn alive(&self) -> bool {
        self.age < self.life
    }
    /// 0 at spawn, 1 at death.
    fn phase(&self) -> f32 {
        (self.age / self.life.max(1e-3)).clamp(0.0, 1.0)
    }
}

pub struct Ambient {
    ember_models: Vec<Arc<Model>>,
    smoke_models: Vec<Arc<Model>>,
    embers: Vec<Particle>,
    smoke: Vec<Particle>,
    pub instances: Vec<ModelInstance>,
    rng: u32,
    clock: f32,
    smoke_debt: f32,
    last_anchor: Option<Vector3<f32>>,
}

fn rand(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

/// Surface-tangent unit vector perpendicular to `up`, chosen by angle.
fn tangent(up: Vector3<f32>, angle: f32) -> Vector3<f32> {
    let helper = if up.z.abs() < 0.9 { Vector3::z() } else { Vector3::x() };
    let u = up.cross(&helper).normalize();
    let v = up.cross(&u);
    u * angle.cos() + v * angle.sin()
}

impl Ambient {
    pub fn new(loader: &mut Loader) -> Self {
        let ember_models = EMBER_SIZES
            .iter()
            .map(|&r| Arc::new(loader_model(loader, "ember", r, [1.0, 0.58, 0.14, 2.0])))
            .collect();
        let smoke_models = SMOKE_SIZES
            .iter()
            .map(|&r| Arc::new(loader_model(loader, "smoke", r, [0.09, 0.07, 0.10, 1.0])))
            .collect();
        Self::with_models(ember_models, smoke_models)
    }

    fn with_models(ember_models: Vec<Arc<Model>>, smoke_models: Vec<Arc<Model>>) -> Self {
        Self {
            ember_models,
            smoke_models,
            embers: vec![
                Particle { age: 1.0, life: 0.0, ..Default::default() };
                EMBER_COUNT
            ],
            smoke: vec![Particle { age: 1.0, life: 0.0, ..Default::default() }; SMOKE_COUNT],
            instances: Vec::with_capacity(EMBER_COUNT + SMOKE_COUNT),
            rng: 0x2545_F491,
            clock: 0.0,
            smoke_debt: 0.0,
            last_anchor: None,
        }
    }

    pub fn free(&self, context: &gpu::Context) {
        for m in self.ember_models.iter().chain(self.smoke_models.iter()) {
            m.free(context);
        }
    }

    /// Advance by `dt` seconds. `anchor` is the car position, `up` the local
    /// surface normal there and `exhausts` the world-space stack mouths.
    pub fn update(
        &mut self,
        dt: f32,
        anchor: Vector3<f32>,
        up: Vector3<f32>,
        exhausts: &[Vector3<f32>],
    ) {
        let dt = dt.clamp(0.0, 0.1);
        let speed = match self.last_anchor.replace(anchor) {
            Some(last) if dt > 1e-4 => (anchor - last).norm() / dt,
            _ => 0.0,
        };
        self.clock += dt;
        let wind = tangent(up, 0.6) * WIND;
        let rng = &mut self.rng;

        for p in &mut self.embers {
            p.age += dt;
            let far = (p.pos - anchor).norm() > FIELD_RADIUS * 1.5;
            if !p.alive() || far {
                let a = rand(rng) * std::f32::consts::TAU;
                let d = FIELD_RADIUS * rand(rng).sqrt();
                p.pos = anchor + tangent(up, a) * d + up * (rand(rng) * FIELD_HEIGHT - 0.8);
                p.vel = up * (0.5 + rand(rng) * 1.1) + wind * (0.4 + rand(rng));
                p.age = 0.0;
                p.life = 2.5 + rand(rng) * 4.0;
            }
            // Gentle turbulence so embers wander rather than rise in lines.
            let jitter = Vector3::new(rand(rng) - 0.5, rand(rng) - 0.5, rand(rng) - 0.5) * 2.4;
            p.vel += jitter * dt;
            p.pos += p.vel * dt;
        }

        // Smoke: a few puffs per second from each stack, more when moving.
        let rate = 7.0 + speed.min(8.0) * 2.5;
        self.smoke_debt += dt * rate * exhausts.len() as f32;
        for p in &mut self.smoke {
            p.age += dt;
            if p.alive() {
                p.vel += (wind * 0.5 + up * 0.35 - p.vel) * (0.8 * dt);
                p.pos += p.vel * dt;
            } else if self.smoke_debt >= 1.0 && !exhausts.is_empty() {
                self.smoke_debt -= 1.0;
                let mouth = exhausts[(rand(rng) * exhausts.len() as f32) as usize % exhausts.len()];
                p.pos = mouth;
                p.vel = up * (0.5 + rand(rng) * 0.5) + tangent(up, rand(rng) * 6.28) * 0.15;
                p.age = 0.0;
                p.life = 1.2 + rand(rng) * 1.3;
            }
        }
        self.smoke_debt = self.smoke_debt.min(4.0);

        self.rebuild_instances();
    }

    /// A spray of fast sparks at an impact.
    pub fn burst(&mut self, at: Vector3<f32>, up: Vector3<f32>, strength: f32) {
        let count = (6.0 + 22.0 * strength.clamp(0.0, 1.0)) as usize;
        let start = (rand(&mut self.rng) * EMBER_COUNT as f32) as usize;
        for k in 0..count {
            let p = &mut self.embers[(start + k) % EMBER_COUNT];
            let rng = &mut self.rng;
            p.pos = at + up * 0.1;
            let side = tangent(up, rand(rng) * std::f32::consts::TAU);
            p.vel = up * (1.0 + rand(rng) * 2.5) + side * (0.8 + rand(rng) * 2.2);
            p.age = 0.0;
            p.life = 0.5 + rand(rng) * 0.6;
        }
    }

    fn rebuild_instances(&mut self) {
        self.instances.clear();
        if self.ember_models.is_empty() || self.smoke_models.is_empty() {
            return;
        }
        let id = UnitQuaternion::identity();
        for (i, p) in self.embers.iter().enumerate() {
            if !p.alive() {
                continue;
            }
            // Fade in over the first 10%, shrink to nothing by the end, and
            // flicker by skipping some frames.
            let ph = p.phase();
            let flick = ((self.clock * 17.0 + i as f32 * 1.7).sin() > -0.55) as u32;
            if flick == 0 {
                continue;
            }
            let stage = if ph < 0.1 { 0 } else if ph < 0.6 { 2 } else if ph < 0.85 { 1 } else { 0 };
            self.instances.push(instance(&self.ember_models[stage], p.pos, id, false));
        }
        for (i, p) in self.smoke.iter().enumerate() {
            if !p.alive() {
                continue;
            }
            let ph = p.phase();
            let stage = ((ph * 5.0) as usize).min(4);
            let stage = [0, 1, 2, 3, 2][stage];
            // A slow roll keeps the facets from all aligning.
            let rot = UnitQuaternion::from_euler_angles(0.0, self.clock * 0.7 + i as f32, self.clock * 0.4);
            self.instances.push(instance(&self.smoke_models[stage], p.pos, rot, false));
        }
    }
}

fn instance(model: &Arc<Model>, pos: Vector3<f32>, rot: UnitQuaternion<f32>, shadow: bool) -> ModelInstance {
    ModelInstance {
        model: model.clone(),
        transform: Isometry3::from_parts(Translation3::from(pos), rot),
        geometry_filter: None,
        casts_shadow: shadow,
    }
}

fn loader_model(loader: &mut Loader, name: &str, radius: f32, color: [f32; 4]) -> Model {
    loader.load_model(&icosahedron(name, radius, color))
}

/// A flat-shaded icosahedron (20 facets) of the given radius.
fn icosahedron(name: &str, radius: f32, color: [f32; 4]) -> ModelDesc {
    let t = (1.0 + 5.0f32.sqrt()) / 2.0;
    let raw = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    let verts: Vec<Vector3<f32>> = raw.iter().map(|v| Vector3::new(v[0], v[1], v[2]).normalize() * radius).collect();
    let faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for f in faces {
        let [a, b, c] = f.map(|i| verts[i]);
        let mut n = (b - a).cross(&(c - a));
        let centroid = (a + b + c) / 3.0;
        let flip = n.dot(&centroid) < 0.0;
        if flip {
            n = -n;
        }
        let n = n.normalize();
        let base = vertices.len() as u32;
        let order = if flip { [a, c, b] } else { [a, b, c] };
        for p in order {
            vertices.push(VertexDesc { pos: Point3::from(p), tex_coords: Point2::new(0.5, 0.5), normal: n });
        }
        indices.push([base, base + 1, base + 2]);
    }
    ModelDesc {
        materials: vec![
            MaterialDesc::default(),
            MaterialDesc {
                name: Some(name.to_owned()),
                base_color_factor: color,
                ..Default::default()
            },
        ],
        geometries: vec![GeometryDesc {
            name: name.to_owned(),
            vertices,
            indices,
            index_type: Some(gpu::IndexType::U32),
            transform: Matrix4::identity(),
            material_index: 1,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bare() -> Ambient {
        Ambient::with_models(Vec::new(), Vec::new())
    }

    #[test]
    fn icosahedron_is_closed_and_outward() {
        let m = icosahedron("t", 0.5, [1.0; 4]);
        let g = &m.geometries[0];
        assert_eq!(g.indices.len(), 20);
        for tri in &g.indices {
            let [a, b, c] = tri.map(|i| g.vertices[i as usize]);
            let n = (b.pos - a.pos).cross(&(c.pos - a.pos));
            assert!(n.dot(&a.normal) > 0.0);
            assert!(a.pos.coords.dot(&a.normal) > 0.0);
        }
    }

    #[test]
    fn particles_respawn_around_a_moving_anchor() {
        let mut a = bare();
        let up = Vector3::y();
        let mut anchor = Vector3::new(100.0, 0.0, 0.0);
        for _ in 0..600 {
            anchor += Vector3::new(0.1, 0.0, 0.0);
            a.update(1.0 / 60.0, anchor, up, &[]);
        }
        // Everything alive stays within the field of the (moving) car.
        for p in a.embers.iter().filter(|p| p.alive()) {
            assert!((p.pos - anchor).norm() < FIELD_RADIUS * 1.6 + FIELD_HEIGHT);
        }
        assert!(a.embers.iter().filter(|p| p.alive()).count() > EMBER_COUNT / 2);
    }

    #[test]
    fn exhausts_emit_smoke_that_rises_and_dies() {
        let mut a = bare();
        let up = Vector3::y();
        let mouth = [Vector3::new(0.0, 0.4, 0.0)];
        for _ in 0..120 {
            a.update(1.0 / 60.0, Vector3::zeros(), up, &mouth);
        }
        let alive: Vec<_> = a.smoke.iter().filter(|p| p.alive()).collect();
        assert!(!alive.is_empty());
        assert!(alive.iter().any(|p| p.pos.y > 0.45));
        // With no emitters the field drains.
        for _ in 0..400 {
            a.update(1.0 / 60.0, Vector3::zeros(), up, &[]);
        }
        assert!(a.smoke.iter().all(|p| !p.alive()));
    }
}
