//! The ash crawler: a segmented scavenger that grazes the lava fields and
//! bolts when a car gets close. Purely visual: its body is a model, its six
//! legs are swung each frame, and it is kept on the ground by projecting its
//! position onto the terrain surface.

use crate::props::{Ring, stand};
use crate::vehicle::{Builder, Tile, model_from, pt};
use nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};
use std::sync::Arc;
use vandals_and_heroes::{Loader, Model, ModelDesc, ModelInstance};

const COUNT: usize = 6;
const GRAZE_SPEED: f32 = 0.7;
const FLEE_SPEED: f32 = 3.6;
/// A car closer than this spooks them.
const FLEE_RANGE: f32 = 9.0;
const DRAW_RANGE: f32 = 80.0;
/// Hip positions (x forward, z side) of the six legs, in body space.
const HIPS: [(f32, f32); 6] = [(-0.34, 0.2), (0.0, 0.22), (0.34, 0.2), (-0.34, -0.2), (0.0, -0.22), (0.34, -0.2)];

struct Crawler {
    pos: Vector3<f32>,
    up: Vector3<f32>,
    /// Heading angle about local up.
    heading: f32,
    gait: f32,
    rng: u32,
    turn_timer: f32,
    speed: f32,
}

pub struct Crawlers {
    body: Arc<Model>,
    leg: Arc<Model>,
    crawlers: Vec<Crawler>,
    pub instances: Vec<ModelInstance>,
}

fn rand(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

impl Crawlers {
    pub fn new(loader: &mut Loader) -> Self {
        Self {
            body: Arc::new(loader.load_model(&body_model())),
            leg: Arc::new(loader.load_model(&leg_model())),
            crawlers: Vec::new(),
            instances: Vec::new(),
        }
    }

    pub fn free(&self, context: &blade_graphics::Context) {
        self.body.free(context);
        self.leg.free(context);
    }

    /// Place the herd around `centre` on dry ground. `ground` projects onto the
    /// terrain; `liquid` takes (phi, alpha).
    pub fn spawn(
        &mut self,
        ring: Ring,
        centre: Vector3<f32>,
        ground: impl Fn(Vector3<f32>) -> Option<Vector3<f32>>,
        liquid: impl Fn(f32, f32) -> bool,
    ) {
        let (phi0, alpha0) = ring.coords(centre);
        let mut rng = 0xC0FF_EE11u32;
        let mut tries = 0;
        while self.crawlers.len() < COUNT && tries < 400 {
            tries += 1;
            let phi = phi0 + (rand(&mut rng) - 0.5) * 0.30;
            let alpha = alpha0 + (rand(&mut rng) - 0.5) * 1.1;
            if liquid(phi, alpha) {
                continue;
            }
            let Some(surface) = ground(ring.point(phi, alpha, ring.radius)) else {
                continue;
            };
            self.crawlers.push(Crawler {
                pos: surface,
                up: ring.up(surface),
                heading: rand(&mut rng) * std::f32::consts::TAU,
                gait: rand(&mut rng) * 6.0,
                rng: rng ^ (self.crawlers.len() as u32 + 1).wrapping_mul(0x9E37_79B1),
                turn_timer: 1.0 + rand(&mut rng) * 3.0,
                speed: GRAZE_SPEED,
            });
        }
        log::info!("Crawlers: {} placed", self.crawlers.len());
    }

    pub fn update(
        &mut self,
        dt: f32,
        car: Vector3<f32>,
        ring: Ring,
        ground: impl Fn(Vector3<f32>) -> Option<Vector3<f32>>,
        liquid: impl Fn(f32, f32) -> bool,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        for c in &mut self.crawlers {
            let local = stand(c.pos, c.up, c.heading);
            let forward = local.rotation * -Vector3::x();
            let away = (c.pos - car) - c.up * (c.pos - car).dot(&c.up);
            let spooked = away.norm() < FLEE_RANGE;
            if spooked {
                // Turn to run directly away from the car.
                let target = away.normalize();
                let turn = forward.cross(&target).dot(&c.up).clamp(-1.0, 1.0);
                c.heading -= turn * 4.0 * dt;
                c.speed += (FLEE_SPEED - c.speed) * (3.0 * dt).min(1.0);
            } else {
                c.turn_timer -= dt;
                if c.turn_timer <= 0.0 {
                    c.heading += (rand(&mut c.rng) - 0.5) * 2.2;
                    c.turn_timer = 1.5 + rand(&mut c.rng) * 3.5;
                }
                c.speed += (GRAZE_SPEED - c.speed) * (2.0 * dt).min(1.0);
            }
            let step = forward * c.speed * dt;
            let next = c.pos + step;
            let (phi, alpha) = ring.coords(next);
            if liquid(phi, alpha) {
                // Never wade into lava: about-face.
                c.heading += std::f32::consts::PI * 0.5;
                c.turn_timer = 0.8;
                c.speed *= 0.5;
            } else if let Some(surface) = ground(next) {
                // Reject cliffs: a crawler won't climb faster than ~60 degrees.
                let rise = (surface - c.pos).dot(&c.up).abs();
                if rise <= step.norm().max(1e-3) * 1.7 + 0.02 {
                    c.pos = surface;
                    c.up = ring.up(surface);
                } else {
                    c.heading += 1.2;
                }
            }
            c.gait += c.speed * dt * 7.0;
        }
        self.rebuild(car);
    }

    fn rebuild(&mut self, viewer: Vector3<f32>) {
        self.instances.clear();
        for c in &self.crawlers {
            if (c.pos - viewer).norm_squared() > DRAW_RANGE * DRAW_RANGE {
                continue;
            }
            let base = stand(c.pos, c.up, c.heading);
            // Body bobs with the gait.
            let bob = 0.015 * (c.gait * 2.0).sin();
            let body = base * Translation3::new(0.0, 0.17 + bob, 0.0);
            self.instances.push(ModelInstance {
                model: self.body.clone(),
                transform: body,
                geometry_filter: None,
                casts_shadow: true,
            });
            for (i, (hx, hz)) in HIPS.iter().enumerate() {
                // Alternating tripod gait: legs 0,3(mirrored),2.. swing in
                // antiphase to their neighbours.
                let phase = c.gait + if (i + i / 3) % 2 == 0 { 0.0 } else { std::f32::consts::PI };
                let swing = 0.5 * phase.sin();
                let lift = 0.05 * phase.cos().max(0.0);
                let side = if *hz > 0.0 { 1.0 } else { -1.0 };
                let yaw = if side > 0.0 { 0.0 } else { std::f32::consts::PI };
                let hip = Translation3::new(*hx, 0.17 + bob + lift, *hz);
                let rot = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw)
                    * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), swing * 0.5);
                self.instances.push(ModelInstance {
                    model: self.leg.clone(),
                    transform: base * Isometry3::from_parts(hip, rot),
                    geometry_filter: None,
                    casts_shadow: false,
                });
            }
        }
    }
}

/// Three armoured segments, a mandibled head and a glowing back-plate.
fn body_model() -> ModelDesc {
    use Tile::*;
    let mut b = Builder::new("crawler body", 1);
    // Front is -X, like the hero car.
    b.frustum((-0.30, 0.0), (-0.07, -0.09), (0.09, 0.11), (0.14, 0.2), (0.12, 0.22), [Rust, Rust, Carbon, Rust, Carbon, Rust]);
    b.frustum((0.0, 0.34), (-0.09, -0.07), (0.11, 0.08), (0.22, 0.19), (0.2, 0.17), [Rust, Rust, Carbon, Hull, Rust, Rust]);
    b.frustum((0.34, 0.62), (-0.07, -0.03), (0.08, 0.03), (0.19, 0.1), (0.15, 0.06), [Rust, Rust, Carbon, Rust, Rust, Carbon]);
    // Head, eyes and mandibles.
    b.frustum((-0.52, -0.30), (-0.05, -0.07), (0.07, 0.09), (0.06, 0.14), (0.05, 0.12), [Carbon, Carbon, Carbon, Carbon, Carbon, Carbon]);
    for s in [-1.0f32, 1.0] {
        b.cuboid([-0.50, 0.05, s * 0.055], [0.012, 0.018, 0.018], [LampRed; 6]);
        b.spike(pt(-0.52, -0.02, s * 0.05), Vector3::new(-0.16, -0.04, s * 0.06), 0.022, Bone);
    }
    // Glowing dorsal plate.
    b.cuboid([0.17, 0.112, 0.0], [0.13, 0.012, 0.1], [LampWarm; 6]);
    b.spike(pt(0.5, 0.05, 0.0), Vector3::new(0.28, 0.0, 0.0), 0.04, Bone);
    let mut model = model_from(vec![b], "crawler atlas");
    model.materials[1].base_color_factor = [1.0; 4];
    model
}

/// One leg hanging from the hip (origin), reaching out and down to the
/// ground. Built for the +Z side; the opposite side is a half-turn about Y.
fn leg_model() -> ModelDesc {
    use Tile::*;
    let mut b = Builder::new("crawler leg", 1);
    let knee = pt(0.0, 0.07, 0.2);
    b.tube(pt(0.0, 0.0, 0.0), knee, 0.022, 0.018, 5, Carbon, true);
    b.tube(knee, pt(0.0, -0.17, 0.3), 0.018, 0.008, 5, Bone, true);
    model_from(vec![b], "crawler atlas")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_valid_and_legs_reach_the_ground() {
        let body = body_model();
        let leg = leg_model();
        for desc in [&body, &leg] {
            for g in &desc.geometries {
                assert!(!g.indices.is_empty());
            }
        }
        // Hip sits 0.17 above the ground; the foot hangs about that far below it.
        let foot = leg.positions().into_iter().map(|p| p.y).fold(f32::MAX, f32::min);
        assert!((foot + 0.17).abs() < 0.03, "foot at {foot}");
    }

    #[test]
    fn crawlers_wander_flee_and_stay_on_the_ground() {
        let ring = Ring { major: 80.0, radius: 14.0 };
        let flat = |p: Vector3<f32>| {
            // A perfectly smooth torus surface.
            let (phi, alpha) = ring.coords(p);
            Some(ring.point(phi, alpha, ring.radius))
        };
        let mut c = Crawlers {
            body: Arc::new(Model { materials: Vec::new(), geometries: Vec::new() }),
            leg: Arc::new(Model { materials: Vec::new(), geometries: Vec::new() }),
            crawlers: Vec::new(),
            instances: Vec::new(),
        };
        let centre = ring.point(0.6, 1.5, ring.radius);
        c.spawn(ring, centre, flat, |_, _| false);
        assert_eq!(c.crawlers.len(), COUNT);
        let start: Vec<_> = c.crawlers.iter().map(|k| k.pos).collect();
        for _ in 0..300 {
            c.update(1.0 / 60.0, centre, ring, flat, |_, _| false);
        }
        let moved = c.crawlers.iter().zip(&start).filter(|(k, s)| (k.pos - **s).norm() > 0.5).count();
        assert!(moved >= COUNT / 2, "only {moved} moved");
        for k in &c.crawlers {
            let (phi, alpha) = ring.coords(k.pos);
            assert!((ring.point(phi, alpha, ring.radius) - k.pos).norm() < 1e-3);
        }
    }

    #[test]
    fn liquid_turns_them_back() {
        let ring = Ring { major: 80.0, radius: 14.0 };
        let flat = |p: Vector3<f32>| {
            let (phi, alpha) = ring.coords(p);
            Some(ring.point(phi, alpha, ring.radius))
        };
        let mut c = Crawlers {
            body: Arc::new(Model { materials: Vec::new(), geometries: Vec::new() }),
            leg: Arc::new(Model { materials: Vec::new(), geometries: Vec::new() }),
            crawlers: Vec::new(),
            instances: Vec::new(),
        };
        let centre = ring.point(0.6, 1.5, ring.radius);
        // Everything beyond phi 0.7 is lava.
        c.spawn(ring, centre, flat, |phi, _| phi > 0.7);
        let lava = |phi: f32, _a: f32| phi > 0.7;
        for _ in 0..1200 {
            c.update(1.0 / 60.0, ring.point(0.0, 1.5, 14.0), ring, flat, lava);
        }
        for k in &c.crawlers {
            assert!(ring.coords(k.pos).0 <= 0.7 + 0.05);
        }
    }
}
