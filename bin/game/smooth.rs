//! Motion polish that never touches the simulation: render interpolation
//! between fixed physics ticks, a damped body jolt, camera shake and the
//! geometry of the visible suspension struts.

use nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};
use std::time::Duration;

/// Physics poses further apart than this in one tick are a teleport (soft
/// respawn, out-of-bounds recovery): show them as they are, never as a
/// streak across the map.
const TELEPORT_DISTANCE: f32 = 1.5;

/// Where inside the current fixed tick the frame lands, 0..=1.
pub fn step_fraction(accumulator: Duration, step: Duration) -> f32 {
    (accumulator.as_secs_f32() / step.as_secs_f32().max(1e-6)).clamp(0.0, 1.0)
}

/// Pose shown for a body that moved from `prev` to `curr` over the last tick.
pub fn blend_pose(prev: &Isometry3<f32>, curr: &Isometry3<f32>, alpha: f32) -> Isometry3<f32> {
    if (curr.translation.vector - prev.translation.vector).norm() > TELEPORT_DISTANCE {
        return *curr;
    }
    prev.lerp_slerp(curr, alpha.clamp(0.0, 1.0))
}

/// Map a one-tick change of chassis velocity (m/s) to a 0..=1 impact strength.
/// Ordinary bumps stay below the threshold; hard landings and rams saturate.
pub fn impact_strength(delta_v: f32) -> f32 {
    const THRESHOLD: f32 = 0.25;
    const FULL: f32 = 1.5;
    ((delta_v - THRESHOLD) / (FULL - THRESHOLD)).clamp(0.0, 1.0)
}

/// A damped three-axis spring on the chassis' rendered orientation. Impacts
/// kick it; it rings down in about half a second. Angles are radians about
/// chassis-local axes.
#[derive(Default)]
pub struct Jolt {
    angle: Vector3<f32>,
    rate: Vector3<f32>,
}

impl Jolt {
    const STIFFNESS: f32 = 160.0;
    const DAMPING: f32 = 8.0;
    const MAX_ANGLE: f32 = 0.18;

    pub fn kick(&mut self, impulse: Vector3<f32>) {
        self.rate += impulse;
    }

    pub fn update(&mut self, dt: f32) {
        // A stalled frame must not blow the spring up: cap the step.
        let dt = dt.clamp(0.0, 0.1);
        // Substep: stiff springs are only stable for small steps.
        let steps = (dt / 0.008).ceil().clamp(1.0, 12.0);
        let h = dt / steps;
        for _ in 0..steps as u32 {
            let accel = -Self::STIFFNESS * self.angle - Self::DAMPING * self.rate;
            self.rate += accel * h;
            self.angle += self.rate * h;
        }
        let len = self.angle.norm();
        if len > Self::MAX_ANGLE {
            self.angle *= Self::MAX_ANGLE / len;
        }
    }

    pub fn rotation(&self) -> UnitQuaternion<f32> {
        UnitQuaternion::from_scaled_axis(self.angle)
    }
}

/// Decaying camera shake driven by impacts.
#[derive(Default)]
pub struct Shake {
    amplitude: f32,
    clock: f32,
}

impl Shake {
    pub fn kick(&mut self, strength: f32) {
        self.amplitude = self.amplitude.max(strength.clamp(0.0, 1.0));
    }

    pub fn update(&mut self, dt: f32) {
        self.clock += dt;
        self.amplitude *= (-7.0 * dt).exp();
        if self.amplitude < 1e-3 {
            self.amplitude = 0.0;
        }
    }

    /// Camera-space offset in metres: x right, y up.
    pub fn offset(&self) -> (f32, f32) {
        let t = self.clock * 38.0;
        let a = self.amplitude * 0.06;
        (a * (t.sin() + 0.5 * (t * 2.3).sin()), a * (t * 1.3 + 1.0).sin())
    }

    #[cfg(test)]
    pub fn active(&self) -> bool {
        self.amplitude > 0.0
    }
}

/// A strut is a housing fixed to the hull and a rod fixed to the wheel hub,
/// both pointing at each other and sliding over one another as the wheel
/// travels. Meshes run along local +Y from their origin.
pub struct Strut {
    pub housing: Isometry3<f32>,
    pub rod: Isometry3<f32>,
}

pub fn strut(mount: Vector3<f32>, hub: Vector3<f32>) -> Strut {
    let axis = (hub - mount).try_normalize(1e-6).unwrap_or(-Vector3::y());
    let to_hub = UnitQuaternion::rotation_between(&Vector3::y(), &axis)
        .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::PI));
    let to_mount = UnitQuaternion::rotation_between(&Vector3::y(), &-axis)
        .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::PI));
    Strut {
        housing: Isometry3::from_parts(Translation3::from(mount), to_hub),
        rod: Isometry3::from_parts(Translation3::from(hub), to_mount),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jolt_survives_stalled_frames() {
        let mut j = Jolt::default();
        j.kick(Vector3::new(3.0, 0.0, -3.0));
        for dt in [5.0, 0.0, 2.5, 0.016, 30.0] {
            j.update(dt);
            let q = j.rotation();
            assert!(q.coords.iter().all(|c| c.is_finite()), "dt {dt}");
            assert!(q.angle() <= Jolt::MAX_ANGLE + 1e-3);
        }
    }

    fn pose(x: f32, yaw: f32) -> Isometry3<f32> {
        Isometry3::from_parts(
            Translation3::new(x, 0.0, 0.0),
            UnitQuaternion::from_euler_angles(0.0, yaw, 0.0),
        )
    }

    #[test]
    fn blend_hits_both_ends_and_midpoint() {
        let (a, b) = (pose(0.0, 0.0), pose(1.0, 0.4));
        assert!((blend_pose(&a, &b, 0.0).translation.x - 0.0).abs() < 1e-6);
        assert!((blend_pose(&a, &b, 1.0).translation.x - 1.0).abs() < 1e-6);
        let mid = blend_pose(&a, &b, 0.5);
        assert!((mid.translation.x - 0.5).abs() < 1e-6);
        assert!((mid.rotation.euler_angles().1 - 0.2).abs() < 1e-5);
    }

    #[test]
    fn blend_does_not_streak_across_teleports() {
        let (a, b) = (pose(0.0, 0.0), pose(50.0, 0.0));
        assert_eq!(blend_pose(&a, &b, 0.3).translation.x, 50.0);
    }

    #[test]
    fn step_fraction_is_clamped() {
        let dt = Duration::from_millis(16);
        assert_eq!(step_fraction(Duration::ZERO, dt), 0.0);
        assert_eq!(step_fraction(Duration::from_millis(40), dt), 1.0);
        assert!((step_fraction(Duration::from_millis(8), dt) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn small_bumps_do_not_register_but_hard_hits_saturate() {
        assert_eq!(impact_strength(0.1), 0.0);
        assert!(impact_strength(0.8) > 0.3 && impact_strength(0.8) < 0.7);
        assert_eq!(impact_strength(5.0), 1.0);
    }

    #[test]
    fn jolt_rings_down_and_stays_bounded() {
        let mut j = Jolt::default();
        j.kick(Vector3::new(40.0, 0.0, -25.0));
        let mut peak = 0.0f32;
        for _ in 0..30 {
            j.update(1.0 / 60.0);
            peak = peak.max(j.rotation().angle());
        }
        assert!(peak > 0.02 && peak <= Jolt::MAX_ANGLE + 1e-4, "peak {peak}");
        for _ in 0..90 {
            j.update(1.0 / 60.0);
        }
        assert!(j.rotation().angle() < 0.005);
    }

    #[test]
    fn shake_decays_to_nothing() {
        let mut s = Shake::default();
        s.kick(1.0);
        assert!(s.active());
        for _ in 0..120 {
            s.update(1.0 / 60.0);
        }
        assert!(!s.active());
        assert_eq!(s.offset(), (0.0, 0.0));
    }

    #[test]
    fn strut_halves_point_at_each_other() {
        let mount = Vector3::new(0.0, 0.2, 0.0);
        let hub = Vector3::new(0.3, -0.1, 0.0);
        let s = strut(mount, hub);
        let along = (hub - mount).normalize();
        let housing_dir = s.housing.rotation * Vector3::y();
        let rod_dir = s.rod.rotation * Vector3::y();
        assert!((housing_dir - along).norm() < 1e-5);
        assert!((rod_dir + along).norm() < 1e-5);
        assert_eq!(s.housing.translation.vector, mount);
        assert_eq!(s.rod.translation.vector, hub);
        // Degenerate and anti-parallel cases stay finite.
        let flat = strut(Vector3::zeros(), Vector3::new(0.0, -1.0, 0.0));
        assert!(flat.housing.rotation.angle().is_finite());
        let flip = strut(Vector3::zeros(), Vector3::new(0.0, 1.0, 0.0));
        assert!(flip.rod.rotation.angle().is_finite());
    }
}
