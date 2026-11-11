//! Vandal bump damage tuning, kept pure so the numbers are testable.
//!
//! The first contact of a session is a lesson, not a wipe: a player who
//! mostly sits still through it should come out above ~60 hull. Later
//! contacts hit at full strength.

/// Hull chipped per vandal bump in the first contact of a session.
pub const FIRST_CONTACT_BUMP_CHIP: f32 = 8.0;
/// Most hull the first contact can take in total (bumps only).
pub const FIRST_CONTACT_DAMAGE_CAP: f32 = 30.0;
/// Seconds between bumps in the first contact (gives time to react).
pub const FIRST_CONTACT_BUMP_COOLDOWN_SECS: f32 = 3.5;
/// Hull chipped per bump in later contacts.
pub const BUMP_CHIP: f32 = 12.0;
/// Seconds between ram / bump events in later contacts.
pub const BUMP_COOLDOWN_SECS: f32 = 2.5;

/// Hull to chip for the next bump of a contact, given how much this
/// contact has already taken. `contact` counts from 1.
pub fn bump_damage(contact: u32, taken: f32) -> f32 {
    if contact <= 1 {
        FIRST_CONTACT_BUMP_CHIP.min((FIRST_CONTACT_DAMAGE_CAP - taken).max(0.0))
    } else {
        BUMP_CHIP
    }
}

/// Seconds a bump or ram blocks the next one in this contact.
pub fn hit_cooldown(contact: u32) -> f32 {
    if contact <= 1 {
        FIRST_CONTACT_BUMP_COOLDOWN_SECS
    } else {
        BUMP_COOLDOWN_SECS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hull left after sitting still through a contact of `threat_secs`:
    /// the chaser arrives after `arrive` s and bumps on every cooldown.
    fn idle_hull(contact: u32, threat_secs: f32, arrive: f32) -> f32 {
        let (mut hull, mut taken, mut t) = (100.0_f32, 0.0, arrive);
        while t < threat_secs {
            let chip = bump_damage(contact, taken);
            hull -= chip;
            taken += chip;
            t += hit_cooldown(contact);
        }
        hull
    }

    #[test]
    fn sitting_still_through_first_contact_keeps_hull_above_sixty() {
        // 16 s threat; the chaser starts 28 m back at 14 m/s (~2 s).
        let hull = idle_hull(1, 16.0, 2.0);
        assert!(hull > 60.0, "{hull}");
        assert!(hull <= 100.0 - 3.0 * FIRST_CONTACT_BUMP_CHIP, "threat must still bite: {hull}");
        // Even an endless first contact is capped.
        assert_eq!(idle_hull(1, 1000.0, 0.0), 100.0 - FIRST_CONTACT_DAMAGE_CAP);
    }

    #[test]
    fn later_contacts_hit_at_full_strength() {
        assert_eq!(bump_damage(2, 50.0), BUMP_CHIP);
        assert_eq!(hit_cooldown(3), BUMP_COOLDOWN_SECS);
        // The old tuning: five or six 12-point bumps → 40 or lower.
        assert!(idle_hull(2, 16.0, 2.0) <= 40.0);
    }

    #[test]
    fn first_contact_cap_rounds_down_the_last_bump() {
        assert_eq!(bump_damage(1, 0.0), FIRST_CONTACT_BUMP_CHIP);
        assert_eq!(bump_damage(1, 24.0), 6.0);
        assert_eq!(bump_damage(1, 30.0), 0.0);
        assert_eq!(bump_damage(0, 40.0), 0.0);
    }
}
