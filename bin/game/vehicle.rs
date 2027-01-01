//! Original hero vehicle: a spiked rust-orange raider buggy, modelled and
//! painted entirely in code (no imported meshes or images).
//!
//! The body is one textured geometry; every surface samples a 4x4 atlas of
//! hand-painted procedural tiles (hull plating, steel, rust, hazard paint,
//! glass, rubber, lamps...). Forward is -X, up is +Y, the axles run along Z,
//! and the extents deliberately match the chassis box the physics was tuned
//! for (see `body_extents_match_the_tuned_chassis`).

use blade_graphics as gpu;
use nalgebra::{Matrix4, Point2, Point3, Vector3};
use vandals_and_heroes::{GeometryDesc, ImageDesc, MaterialDesc, ModelDesc, VertexDesc};

const ATLAS_PX: u32 = 256;
const TILES_PER_ROW: u32 = 4;
const TILE_PX: u32 = ATLAS_PX / TILES_PER_ROW;
/// Metres of surface one atlas tile covers before a face would stretch it.
const TILE_M: f32 = 0.45;

#[derive(Clone, Copy)]
pub enum Tile {
    Hull = 0,
    Steel,
    Rust,
    Hazard,
    Glass,
    Rubber,
    LampWarm,
    Cream,
    Teal,
    Bone,
    LampRed,
    Brass,
    Carbon,
    Emblem,
    HullLight,
    #[allow(dead_code)]
    Plain,
}

// ---------------------------------------------------------------------------
// Mesh construction
// ---------------------------------------------------------------------------

pub struct Builder {
    geom: GeometryDesc,
    counter: u32,
}

fn hash(n: u32) -> f32 {
    let mut h = n.wrapping_mul(0x9E37_79B1) ^ 0x85EB_CA6B;
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65535.0
}

impl Builder {
    pub fn new(name: &str, material_index: usize) -> Self {
        Self {
            geom: GeometryDesc {
                name: name.to_owned(),
                vertices: Vec::new(),
                indices: Vec::new(),
                index_type: Some(gpu::IndexType::U32),
                transform: Matrix4::identity(),
                material_index,
            },
            counter: 0,
        }
    }

    fn uv(&self, tile: Tile, u: f32, v: f32) -> Point2<f32> {
        let t = tile as u32;
        let (tx, ty) = ((t % TILES_PER_ROW) as f32, (t / TILES_PER_ROW) as f32);
        // Stay half a texel inside the tile so neighbours never bleed in.
        let inset = 1.5 / TILE_PX as f32;
        let span = 1.0 - 2.0 * inset;
        Point2::new(
            (tx + inset + u.clamp(0.0, 1.0) * span) / TILES_PER_ROW as f32,
            (ty + inset + v.clamp(0.0, 1.0) * span) / TILES_PER_ROW as f32,
        )
    }

    /// A flat polygon (3 or 4 points, in any winding) facing along `hint`.
    pub fn poly(&mut self, pts: &[Point3<f32>], hint: Vector3<f32>, tile: Tile) {
        assert!(pts.len() == 3 || pts.len() == 4);
        // uv from the first corner; wrap the pairing with the points so a
        // winding flip keeps the texture upright.
        let (u1, v1) = if pts.len() == 4 {
            ((pts[1] - pts[0]).norm(), (pts[3] - pts[0]).norm())
        } else {
            ((pts[1] - pts[0]).norm(), (pts[2] - pts[0]).norm())
        };
        self.counter += 1;
        let ru = (u1 / TILE_M).clamp(0.05, 1.0);
        let rv = (v1 / TILE_M).clamp(0.05, 1.0);
        let ou = hash(self.counter) * (1.0 - ru);
        let ov = hash(self.counter ^ 0xA5A5) * (1.0 - rv);
        let corner_uv: [(f32, f32); 4] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let mut verts: Vec<(Point3<f32>, (f32, f32))> = pts
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let c = if pts.len() == 3 {
                    [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)][i]
                } else {
                    corner_uv[i]
                };
                (p, (ou + c.0 * ru, ov + c.1 * rv))
            })
            .collect();
        let n = (verts[1].0 - verts[0].0).cross(&(verts[verts.len() - 1].0 - verts[0].0));
        if n.dot(&hint) < 0.0 {
            verts[1..].reverse();
        }
        let normal = (verts[1].0 - verts[0].0)
            .cross(&(verts[2].0 - verts[0].0))
            .try_normalize(1e-9);
        let Some(normal) = normal else {
            return;
        };
        let first = self.geom.vertices.len() as u32;
        for (pos, (u, v)) in &verts {
            self.geom.vertices.push(VertexDesc {
                pos: *pos,
                tex_coords: self.uv(tile, *u, *v),
                normal,
            });
        }
        for i in 1..(verts.len() as u32 - 1) {
            self.geom.indices.push([first, first + i, first + i + 1]);
        }
    }

    fn poly_around(&mut self, pts: &[Point3<f32>], center: Point3<f32>, tile: Tile) {
        let c = pts.iter().fold(Vector3::zeros(), |a, p| a + p.coords) / pts.len() as f32;
        self.poly(pts, c - center.coords, tile);
    }

    /// Hexahedron from 8 corners in the landmark box order (x bit, y bit, z
    /// bit: 0=(-,-,-) 1=(+,-,-) 2=(+,+,-) 3=(-,+,-) then the same at +z).
    /// `tiles` are for -z, +z, bottom, top, -x, +x.
    pub fn hexa(&mut self, c: [Point3<f32>; 8], tiles: [Tile; 6]) {
        let center = Point3::from(c.iter().fold(Vector3::zeros(), |a, p| a + p.coords) / 8.0);
        let faces = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 2, 6, 7],
            [0, 3, 7, 4],
            [1, 2, 6, 5],
        ];
        for (face, tile) in faces.iter().zip(tiles) {
            let pts = face.map(|i| c[i]);
            self.poly_around(&pts, center, tile);
        }
    }

    pub fn cuboid(&mut self, center: [f32; 3], half: [f32; 3], tiles: [Tile; 6]) {
        let [x, y, z] = center;
        let [a, b, c] = half;
        self.hexa(
            [
                [-a, -b, -c],
                [a, -b, -c],
                [a, b, -c],
                [-a, b, -c],
                [-a, -b, c],
                [a, -b, c],
                [a, b, c],
                [-a, b, c],
            ]
            .map(|[dx, dy, dz]| Point3::new(x + dx, y + dy, z + dz)),
            tiles,
        );
    }

    /// Box tapering along X: `x` = (front, rear) ends, every other pair is the value
    /// at the front and rear end.
    pub fn frustum(
        &mut self,
        x: (f32, f32),
        bottom: (f32, f32),
        top: (f32, f32),
        half_bottom: (f32, f32),
        half_top: (f32, f32),
        tiles: [Tile; 6],
    ) {
        self.hexa(
            [
                Point3::new(x.0, bottom.0, -half_bottom.0),
                Point3::new(x.1, bottom.1, -half_bottom.1),
                Point3::new(x.1, top.1, -half_top.1),
                Point3::new(x.0, top.0, -half_top.0),
                Point3::new(x.0, bottom.0, half_bottom.0),
                Point3::new(x.1, bottom.1, half_bottom.1),
                Point3::new(x.1, top.1, half_top.1),
                Point3::new(x.0, top.0, half_top.0),
            ],
            tiles,
        );
    }

    fn basis(axis: Vector3<f32>) -> (Vector3<f32>, Vector3<f32>) {
        let helper = if axis.y.abs() < 0.9 { Vector3::y() } else { Vector3::x() };
        let u = axis.cross(&helper).normalize();
        (u, axis.cross(&u).normalize())
    }

    /// Straight tube between two points, faceted into `segs` sides.
    pub fn tube(&mut self, a: Point3<f32>, b: Point3<f32>, ra: f32, rb: f32, segs: usize, tile: Tile, caps: bool) {
        let axis = (b - a).normalize();
        let (u, v) = Self::basis(axis);
        let ring = |p: Point3<f32>, r: f32, i: usize| {
            let t = i as f32 / segs as f32 * std::f32::consts::TAU;
            p + (u * t.cos() + v * t.sin()) * r
        };
        let mid = nalgebra::center(&a, &b);
        for i in 0..segs {
            let q = [ring(a, ra, i), ring(a, ra, i + 1), ring(b, rb, i + 1), ring(b, rb, i)];
            self.poly_around(&q, mid, tile);
        }
        if caps {
            for (p, r, dir) in [(a, ra, -axis), (b, rb, axis)] {
                for i in 0..segs {
                    self.poly(&[p, ring(p, r, i), ring(p, r, i + 1)], dir, tile);
                }
            }
        }
    }

    /// Four-sided pyramid.
    pub fn spike(&mut self, base: Point3<f32>, dir: Vector3<f32>, r: f32, tile: Tile) {
        let axis = dir.normalize();
        let (u, v) = Self::basis(axis);
        let apex = base + dir;
        let corner = |i: usize| {
            let t = (i as f32 + 0.5) * std::f32::consts::FRAC_PI_2;
            base + (u * t.cos() + v * t.sin()) * r
        };
        let heart = base + dir * 0.3;
        for i in 0..4 {
            self.poly_around(&[corner(i), corner(i + 1), apex], heart, tile);
        }
    }

    /// Solid of revolution about the local Z axis, from a profile of
    /// (radius, z) points walked so that (dz, -dr) points outward.
    fn lathe(&mut self, profile: &[(f32, f32)], segs: usize, tile: Tile) {
        for w in profile.windows(2) {
            let ((r0, z0), (r1, z1)) = (w[0], w[1]);
            let (dr, dz) = (r1 - r0, z1 - z0);
            for i in 0..segs {
                let t0 = i as f32 / segs as f32 * std::f32::consts::TAU;
                let t1 = (i + 1) as f32 / segs as f32 * std::f32::consts::TAU;
                let tm = 0.5 * (t0 + t1);
                let p = |r: f32, z: f32, t: f32| Point3::new(r * t.cos(), r * t.sin(), z);
                let hint = Vector3::new(dz * tm.cos(), dz * tm.sin(), -dr);
                self.poly(&[p(r0, z0, t0), p(r0, z0, t1), p(r1, z1, t1), p(r1, z1, t0)], hint, tile);
            }
        }
    }
}

pub fn model_from(builders: Vec<Builder>, material: &str) -> ModelDesc {
    ModelDesc {
        materials: vec![
            MaterialDesc::default(),
            MaterialDesc {
                name: Some(material.to_owned()),
                base_color_factor: [1.0; 4],
                base_color_image: Some(atlas()),
                ..Default::default()
            },
        ],
        geometries: builders.into_iter().map(|b| b.geom).collect(),
    }
}

pub fn pt(x: f32, y: f32, z: f32) -> Point3<f32> {
    Point3::new(x, y, z)
}

/// The chassis: ram, hull, cab, roll cage, stacks. Rust-orange with a cream
/// roof and teal trim — the Heroes' livery. Mirrors across Z.
pub fn body_model(scale: f32) -> ModelDesc {
    use Tile::*;
    let mut b = Builder::new("raider hull", 1);

    // Lower tub, with a belly skid plate that sets the lowest point.
    b.frustum((-0.74, 0.84), (-0.19, -0.19), (0.06, 0.06), (0.24, 0.27), (0.31, 0.33),
        [Hull, Hull, Steel, HullLight, Hull, Hull]);
    b.cuboid([0.0, -0.235, 0.0], [0.40, 0.035, 0.20], [Steel; 6]);
    // Hood sloping into the cab, with warm lamps, a brass blower and four
    // intake stacks.
    b.frustum((-0.84, -0.06), (0.04, 0.06), (0.12, 0.21), (0.27, 0.31), (0.24, 0.28),
        [Hull, Hull, Steel, HullLight, Hull, Hull]);
    for s in [-1.0f32, 1.0] {
        b.cuboid([-0.845, 0.08, s * 0.19], [0.012, 0.035, 0.05], [LampWarm; 6]);
    }
    b.cuboid([-0.38, 0.265, 0.0], [0.13, 0.045, 0.10], [Brass; 6]);
    for i in 0..4 {
        let z = -0.075 + i as f32 * 0.05;
        let x = -0.45 + 0.03 * i as f32;
        b.tube(pt(x, 0.28, z), pt(x + 0.04, 0.345, z), 0.022, 0.03, 6, Steel, true);
    }
    // Cab: slanted glass windscreen, cream roof, hero emblem on the doors.
    let cab = [
        pt(-0.06, 0.06, -0.31),
        pt(0.44, 0.06, -0.32),
        pt(0.40, 0.31, -0.25),
        pt(0.10, 0.22, -0.23),
        pt(-0.06, 0.06, 0.31),
        pt(0.44, 0.06, 0.32),
        pt(0.40, 0.31, 0.25),
        pt(0.10, 0.22, 0.23),
    ];
    b.hexa(cab, [Hull, Hull, Steel, Cream, Glass, Hull]);
    for (s, f) in [(-1.0f32, [0, 1, 2, 3]), (1.0, [4, 5, 6, 7])] {
        // Point on the side face at (u along the cab, v up), pushed off the
        // plating so the decal never z-fights it.
        let on = |u: f32, v: f32| {
            let [c0, c1, c2, c3] = f.map(|i| cab[i].coords);
            let p = (c0 * (1.0 - u) + c1 * u) * (1.0 - v) + (c3 * (1.0 - u) + c2 * u) * v;
            Point3::from(p + Vector3::new(0.0, 0.0, s * 0.004))
        };
        let out = Vector3::new(0.0, 0.0, s);
        b.poly(&[on(0.08, 0.3), on(0.62, 0.3), on(0.62, 0.82), on(0.08, 0.82)], out, Glass);
        b.poly(&[on(0.70, 0.15), on(0.94, 0.15), on(0.94, 0.62), on(0.70, 0.62)], out, Emblem);
    }
    // Rear bed: side boards, tailgate, cargo.
    for s in [-1.0f32, 1.0] {
        b.cuboid([0.66, 0.12, s * 0.31], [0.22, 0.06, 0.015], [Rust; 6]);
    }
    b.cuboid([0.86, 0.12, 0.0], [0.015, 0.06, 0.30], [Rust, Rust, Rust, Rust, Hazard, Rust]);
    b.tube(pt(0.62, 0.06, -0.10), pt(0.62, 0.21, -0.10), 0.075, 0.075, 8, Teal, true);
    b.cuboid([0.64, 0.10, 0.14], [0.07, 0.04, 0.06], [Carbon, Carbon, Carbon, Hull, Carbon, Carbon]);
    // Roll cage over the bed: two hoops and two roof rails.
    for (x, h) in [(0.50, 0.33), (0.80, 0.34)] {
        for s in [-1.0f32, 1.0] {
            b.tube(pt(x, 0.06, s * 0.27), pt(x, h, s * 0.2), 0.016, 0.016, 5, Steel, false);
        }
        b.tube(pt(x, h, -0.2), pt(x, h, 0.2), 0.016, 0.016, 5, Steel, false);
    }
    for s in [-1.0f32, 1.0] {
        b.tube(pt(0.50, 0.33, s * 0.2), pt(0.80, 0.34, s * 0.2), 0.014, 0.014, 5, Steel, false);
    }
    // Twin exhaust stacks at the tail, flaring at the top (the roofline max).
    for s in [-1.0f32, 1.0] {
        b.tube(pt(0.80, 0.0, s * 0.20), pt(0.80, 0.30, s * 0.20), 0.03, 0.03, 8, Carbon, false);
        b.tube(pt(0.80, 0.30, s * 0.20), pt(0.80, 0.36, s * 0.20), 0.03, 0.05, 8, Steel, true);
    }
    // Rear bumper with hazard paint and tail lamps.
    b.frustum((0.86, 1.04), (-0.12, -0.10), (0.00, 0.00), (0.30, 0.28), (0.30, 0.28),
        [Steel, Steel, Steel, Hazard, Steel, Hazard]);
    for s in [-1.0f32, 1.0] {
        b.cuboid([0.865, 0.08, s * 0.22], [0.012, 0.03, 0.06], [LampRed; 6]);
    }
    // Side armour sill with a row of outward bone spikes (the track maximum)
    // and a hazard stripe.
    b.cuboid([0.09, -0.02, 0.0], [0.43, 0.10, 0.375], [Rust, Rust, Steel, Rust, Rust, Rust]);
    for s in [-1.0f32, 1.0] {
        for i in 0..4 {
            let x = -0.28 + i as f32 * 0.2;
            b.spike(pt(x, -0.02, s * 0.375), Vector3::new(0.0, 0.0, s * 0.205), 0.035, Bone);
        }
        b.poly(&[pt(-0.30, -0.12, s * 0.3765), pt(0.50, -0.12, s * 0.3765), pt(0.50, -0.07, s * 0.3765), pt(-0.30, -0.07, s * 0.3765)],
            Vector3::new(0.0, 0.0, s), Hazard);
    }
    // Front ram: a splitting wedge with a bone-spike crown.
    b.frustum((-1.08, -0.74), (-0.10, -0.15), (0.07, 0.13), (0.07, 0.29), (0.07, 0.29),
        [Steel, Steel, Steel, Teal, Steel, Steel]);
    for (z, len) in [(-0.2f32, 0.08f32), (-0.1, 0.08), (0.0, 0.12), (0.1, 0.08), (0.2, 0.08)] {
        let edge = -1.08 + ((z.abs() - 0.07).max(0.0) / 0.22) * 0.34;
        b.spike(pt(edge, -0.015, z), Vector3::new(-len, 0.0, 0.0), 0.03, Bone);
    }
    // Upswept horn spikes on the shoulders.
    for s in [-1.0f32, 1.0] {
        b.spike(pt(-0.84, 0.12, s * 0.22), Vector3::new(-0.12, 0.17, 0.0), 0.028, Bone);
    }
    model_from_scaled(vec![b], "hull atlas", scale)
}

fn model_from_scaled(builders: Vec<Builder>, material: &str, scale: f32) -> ModelDesc {
    let mut model = model_from(builders, material);
    if (scale - 1.0).abs() > 1e-6 {
        for g in &mut model.geometries {
            g.transform = Matrix4::new_scaling(scale);
        }
    }
    model
}

/// One wheel with its axle along Z: chunky chevron tyre, steel rim with
/// spokes and bone lug spikes on both faces.
pub fn wheel_model(radius: f32, half_width: f32) -> ModelDesc {
    use Tile::*;
    let (r, hw) = (radius, half_width);
    let mut b = Builder::new("raider wheel", 1);
    // Tyre: sidewall in, shoulder, tread across, shoulder, sidewall out.
    let tyre = [
        (0.62 * r, -hw),
        (0.86 * r, -hw * 0.98),
        (0.97 * r, -hw * 0.62),
        (r, -hw * 0.4),
        (r, hw * 0.4),
        (0.97 * r, hw * 0.62),
        (0.86 * r, hw * 0.98),
        (0.62 * r, hw),
    ];
    b.lathe(&tyre, 14, Rubber);
    // Steel rim face on both sides: a sunk disc and a raised hub.
    for s in [-1.0f32, 1.0] {
        let z = s * hw;
        let face = [(0.62 * r, z), (0.58 * r, z * 0.9), (0.18 * r, z * 0.9), (0.18 * r, z * 1.05), (0.10 * r, z * 1.05)];
        let profile: Vec<(f32, f32)> = if s > 0.0 { face.to_vec() } else { face.iter().rev().copied().collect() };
        b.lathe(&profile, 12, Steel);
        for i in 0..6 {
            let t = i as f32 / 6.0 * std::f32::consts::TAU;
            b.spike(pt(0.46 * r * t.cos(), 0.46 * r * t.sin(), z * 0.92), Vector3::new(0.0, 0.0, s * 0.055), 0.016, Bone);
        }
    }
    model_from(vec![b], "wheel atlas")
}

/// The vandal raider: a low, spiked hover-mechos with a prow blade, side
/// pods, red slit eyes and an ember-bright thruster. Faces -X like the hero.
pub fn vandal_model() -> ModelDesc {
    use Tile::*;
    let mut b = Builder::new("vandal hull", 1);
    let mut glow = Builder::new("vandal glow", 2);
    // Wedge hull and a hunched canopy.
    b.frustum((-0.90, 0.80), (-0.12, -0.16), (0.14, 0.30), (0.12, 0.42), (0.10, 0.34),
        [Steel, Steel, Carbon, Rust, Steel, Steel]);
    b.frustum((-0.20, 0.40), (0.14, 0.30), (0.26, 0.40), (0.16, 0.24), (0.08, 0.14),
        [Carbon, Carbon, Carbon, Rust, Glass, Carbon]);
    // Prow blade and a crown of spikes.
    b.frustum((-1.28, -0.90), (-0.10, -0.12), (0.00, 0.14), (0.02, 0.12), (0.02, 0.12),
        [Rust, Rust, Rust, Hazard, Rust, Rust]);
    for z in [-0.09f32, 0.0, 0.09] {
        b.spike(pt(-1.24, 0.02, z), Vector3::new(-0.2, 0.0, 0.0), 0.03, Bone);
    }
    // Wide low skirt with swept-back horns on both sides.
    b.frustum((-0.30, 0.60), (-0.20, -0.20), (0.05, 0.05), (0.52, 0.52), (0.46, 0.46),
        [Rust, Rust, Steel, Rust, Rust, Rust]);
    for s in [-1.0f32, 1.0] {
        for i in 0..3 {
            b.spike(pt(-0.1 + i as f32 * 0.3, -0.07, s * 0.5), Vector3::new(0.0, 0.0, s * 0.22), 0.04, Bone);
        }
        b.spike(pt(0.5, 0.2, s * 0.30), Vector3::new(0.25, 0.4, s * 0.1), 0.04, Bone);
        glow.cuboid([-0.905, 0.10, s * 0.13], [0.012, 0.018, 0.06], [LampRed; 6]);
    }
    // Glowing thruster cone at the tail.
    glow.tube(pt(0.80, 0.05, 0.0), pt(1.08, 0.05, 0.0), 0.05, 0.14, 8, LampWarm, true);
    ModelDesc {
        materials: vec![
            MaterialDesc::default(),
            MaterialDesc {
                name: Some("vandal atlas".to_owned()),
                base_color_factor: [1.0; 4],
                base_color_image: Some(atlas()),
                ..Default::default()
            },
            MaterialDesc {
                name: Some("vandal glow".to_owned()),
                base_color_factor: [1.0, 1.0, 1.0, 2.0],
                base_color_image: Some(atlas()),
                ..Default::default()
            },
        ],
        geometries: vec![b.geom, glow.geom],
    }
}

/// Shock housing, fixed to the hull. Runs along local +Y from its origin.
pub fn strut_housing_model() -> ModelDesc {
    let mut b = Builder::new("strut housing", 1);
    b.tube(pt(0.0, 0.0, 0.0), pt(0.0, 0.14, 0.0), 0.028, 0.028, 8, Tile::Carbon, true);
    b.tube(pt(0.0, 0.03, 0.0), pt(0.0, 0.11, 0.0), 0.036, 0.036, 8, Tile::Brass, true);
    model_from(vec![b], "strut atlas")
}

/// Polished rod, fixed to the wheel hub. Runs along local +Y from its origin.
pub fn strut_rod_model() -> ModelDesc {
    let mut b = Builder::new("strut rod", 1);
    b.tube(pt(0.0, 0.0, 0.0), pt(0.0, 0.14, 0.0), 0.015, 0.015, 6, Tile::Steel, true);
    b.tube(pt(0.0, 0.0, 0.0), pt(0.0, 0.03, 0.0), 0.024, 0.024, 6, Tile::Bone, true);
    model_from(vec![b], "strut atlas")
}

// ---------------------------------------------------------------------------
// Atlas painting
// ---------------------------------------------------------------------------

fn h2(x: i32, y: i32, s: u32) -> f32 {
    hash((x as u32).wrapping_mul(73856093) ^ (y as u32).wrapping_mul(19349663) ^ s.wrapping_mul(83492791))
}

fn noise(x: f32, y: f32, s: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let (u, v) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = h2(xi, yi, s) * (1.0 - u) + h2(xi + 1, yi, s) * u;
    let b = h2(xi, yi + 1, s) * (1.0 - u) + h2(xi + 1, yi + 1, s) * u;
    a * (1.0 - v) + b * v
}

fn mixc(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn scale(c: [f32; 3], k: f32) -> [f32; 3] {
    [c[0] * k, c[1] * k, c[2] * k]
}

/// Painted metal with panel seams, rivets, chipped edges and streaks.
fn plating(x: i32, y: i32, base: [f32; 3], s: u32) -> [f32; 3] {
    let (fx, fy) = (x as f32, y as f32);
    let mut c = base;
    c = scale(c, 0.9 + 0.2 * noise(fx * 0.15, fy * 0.15, s));
    let (mx, my) = (x.rem_euclid(32), y.rem_euclid(32));
    let seam = mx == 0 || my == 0;
    let lip = mx == 1 || my == 1;
    if seam {
        c = scale(c, 0.45);
    } else if lip {
        c = scale(c, 1.18);
    }
    // Rivets at the panel corners.
    for (rx, ry) in [(5, 5), (27, 5), (5, 27), (27, 27)] {
        let d = ((mx - rx) * (mx - rx) + (my - ry) * (my - ry)) as f32;
        if d < 3.0 {
            c = mixc(c, scale(base, 1.45), 0.7);
        } else if d < 6.5 {
            c = scale(c, 0.6);
        }
    }
    // Rain streaks and chipped paint exposing grey metal near seams.
    let streak = noise(fx * 0.5, fy * 0.04, s + 3);
    c = mixc(c, scale(c, 0.55), ((streak - 0.62) * 4.0).clamp(0.0, 0.7));
    let wear = noise(fx * 0.22, fy * 0.22, s + 9);
    let near_seam = (mx.min(31 - mx).min(my).min(31 - my)) as f32;
    if wear > 0.64 && near_seam < 6.0 {
        c = mixc(c, [0.47, 0.45, 0.43], 0.85);
    }
    if h2(x, y, s + 1) > 0.985 {
        c = scale(c, 0.5);
    }
    c
}

fn paint(tile: u32, x: i32, y: i32) -> [f32; 3] {
    let (fx, fy) = (x as f32, y as f32);
    let n = noise(fx * 0.2, fy * 0.2, tile);
    match tile {
        0 => plating(x, y, [0.84, 0.38, 0.14], 1),
        1 => {
            let mut c = scale([0.22, 0.24, 0.29], 0.85 + 0.3 * n);
            let (mx, my) = (x.rem_euclid(32), y.rem_euclid(32));
            if mx == 0 || my == 0 {
                c = scale(c, 0.5);
            }
            if h2(x / 2, y / 6, 2) > 0.93 {
                c = mixc(c, [0.55, 0.57, 0.6], 0.5);
            }
            c
        }
        2 => {
            let blotch = noise(fx * 0.09, fy * 0.09, 4);
            let mut c = mixc([0.38, 0.17, 0.09], [0.66, 0.34, 0.14], blotch);
            c = scale(c, 0.8 + 0.4 * n);
            if noise(fx * 0.3, fy * 0.3, 5) > 0.74 {
                c = mixc(c, [0.22, 0.1, 0.07], 0.7);
            }
            c
        }
        3 => {
            let d = ((x + y) / 12) % 2 == 0;
            let c = if d { [0.95, 0.74, 0.1] } else { [0.08, 0.08, 0.09] };
            scale(c, 0.85 + 0.25 * n)
        }
        4 => {
            let edge = x < 3 || y < 3 || x > 60 || y > 60;
            let t = ((x + y) as f32 - 70.0).abs();
            let mut c = mixc([0.09, 0.22, 0.27], [0.18, 0.40, 0.46], fy / 64.0);
            if t < 6.0 {
                c = mixc(c, [0.75, 0.92, 0.95], 0.45);
            } else if (t - 14.0).abs() < 2.0 {
                c = mixc(c, [0.75, 0.92, 0.95], 0.25);
            }
            if edge { [0.06, 0.06, 0.07] } else { c }
        }
        5 => {
            // Chevron tread on dark rubber.
            let row = (y.rem_euclid(16)) as f32;
            let off = (x as f32 - 32.0).abs() * 0.5;
            let bar = ((row + off) % 16.0) < 6.0;
            let c = if bar { [0.13, 0.13, 0.15] } else { [0.05, 0.05, 0.06] };
            scale(c, 0.8 + 0.5 * noise(fx * 0.5, fy * 0.5, 6))
        }
        6 => {
            let d = (((x - 32) * (x - 32) + (y - 32) * (y - 32)) as f32).sqrt() / 32.0;
            mixc([1.0, 0.97, 0.78], [1.0, 0.62, 0.15], d.powf(1.5))
        }
        7 => {
            let mut c = plating(x, y, [0.88, 0.82, 0.68], 7);
            if (20..28).contains(&y) {
                c = mixc(c, [0.12, 0.55, 0.55], 0.9);
            }
            c
        }
        8 => plating(x, y, [0.10, 0.56, 0.56], 8),
        9 => {
            let g = noise(fx * 0.08, fy * 0.6, 10);
            scale(mixc([0.78, 0.7, 0.55], [0.93, 0.88, 0.76], g), 0.9 + 0.2 * n)
        }
        10 => {
            let d = (((x - 32) * (x - 32) + (y - 32) * (y - 32)) as f32).sqrt() / 32.0;
            mixc([1.0, 0.5, 0.3], [0.62, 0.05, 0.05], d)
        }
        11 => {
            let mut c = scale([0.70, 0.50, 0.18], 0.8 + 0.4 * n);
            if (y / 8) % 2 == 0 {
                c = scale(c, 0.78);
            }
            c
        }
        12 => scale([0.09, 0.09, 0.11], 0.8 + 0.6 * n),
        13 => {
            // Heroes sigil: teal roundel on cream with a rust chevron.
            let (dx, dy) = ((x - 32) as f32, (y - 32) as f32);
            let d = (dx * dx + dy * dy).sqrt();
            let mut c = plating(x, y, [0.88, 0.82, 0.68], 13);
            if (18.0..26.0).contains(&d) {
                c = [0.10, 0.52, 0.52];
            }
            if d < 18.0 {
                c = mixc(c, [0.12, 0.38, 0.40], 0.85);
                if dy > -dx.abs() * 0.9 + 4.0 && dy < -dx.abs() * 0.9 + 12.0 {
                    c = [0.90, 0.45, 0.16];
                }
            }
            c
        }
        14 => plating(x, y, [0.94, 0.50, 0.22], 14),
        _ => [0.5, 0.5, 0.5],
    }
}

/// The 256x256 RGBA8 sRGB atlas, 4x4 tiles of 64 px.
pub fn atlas() -> ImageDesc {
    let mut rgba = vec![255u8; (ATLAS_PX * ATLAS_PX * 4) as usize];
    for py in 0..ATLAS_PX {
        for px in 0..ATLAS_PX {
            let tile = (py / TILE_PX) * TILES_PER_ROW + px / TILE_PX;
            let c = paint(tile, (px % TILE_PX) as i32, (py % TILE_PX) as i32);
            let i = ((py * ATLAS_PX + px) * 4) as usize;
            for k in 0..3 {
                rgba[i + k] = (c[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    ImageDesc { width: ATLAS_PX, height: ATLAS_PX, rgba }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aabb(model: &ModelDesc) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in model.positions() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    #[test]
    fn body_extents_match_the_tuned_chassis() {
        // The retired GLB body, non-wheel parts: physics mass, inertia and the
        // corner colliders derive from this box, so the new hull must fill it.
        let (lo, hi) = aabb(&body_model(1.0));
        for (got, want) in lo.iter().zip([-1.20, -0.27, -0.58]) {
            assert!((got - want).abs() < 0.04, "min {lo:?}");
        }
        for (got, want) in hi.iter().zip([1.04, 0.36, 0.60]) {
            assert!((got - want).abs() < 0.04, "max {hi:?}");
        }
    }

    #[test]
    fn faces_are_wound_outward_and_uvs_stay_in_the_atlas() {
        for model in [body_model(1.0), wheel_model(0.15, 0.09)] {
            for g in &model.geometries {
                assert!(!g.indices.is_empty());
                for tri in &g.indices {
                    let [a, b, c] = tri.map(|i| g.vertices[i as usize]);
                    let n = (b.pos - a.pos).cross(&(c.pos - a.pos));
                    assert!(n.dot(&a.normal) >= 0.0);
                    assert!((a.normal.norm() - 1.0).abs() < 1e-4);
                }
                for v in &g.vertices {
                    assert!((0.0..=1.0).contains(&v.tex_coords.x));
                    assert!((0.0..=1.0).contains(&v.tex_coords.y));
                }
            }
        }
    }

    #[test]
    fn vandal_is_a_valid_closed_hull() {
        let m = vandal_model();
        assert_eq!(m.geometries.len(), 2);
        let (lo, hi) = aabb(&m);
        assert!(lo[0] < -1.2 && hi[0] > 1.0, "{lo:?} {hi:?}");
        for g in &m.geometries {
            for tri in &g.indices {
                let [a, b, c] = tri.map(|i| g.vertices[i as usize]);
                assert!((b.pos - a.pos).cross(&(c.pos - a.pos)).dot(&a.normal) >= 0.0);
            }
        }
    }

    #[test]
    fn atlas_is_fully_painted_and_opaque() {
        let img = atlas();
        assert_eq!(img.rgba.len(), (img.width * img.height * 4) as usize);
        assert!(img.rgba.chunks(4).all(|p| p[3] == 255));
        // Tiles must differ from each other.
        let avg = |t: u32| {
            let (tx, ty) = ((t % 4) * 64, (t / 4) * 64);
            let mut s = 0u32;
            for y in 0..64 {
                for x in 0..64 {
                    let i = (((ty + y) * 256 + tx + x) * 4) as usize;
                    s += img.rgba[i] as u32 + img.rgba[i + 1] as u32 * 3 + img.rgba[i + 2] as u32 * 7;
                }
            }
            s
        };
        assert_ne!(avg(0), avg(8));
        assert_ne!(avg(1), avg(5));
    }
}
