//! Vandal raider ambush on the scrap haul: a pure state machine.
//!
//! After the depot claim Ash-Runner hauls scrap to the ridge cache. A
//! raider rig closes from behind; touching the car while it is not met
//! nose-first steals the scrap. The raider dashes off along climbable
//! ground, then, overloaded, crawls; when the hero closes in it turns and
//! charges. Meeting the charge with a ram (relative closing speed at or
//! above the vandal ram threshold) or a spike takes the scrap back; a
//! glancing contact is a sideswipe and it runs again. Too far for too
//! long, or too long overall, and the scrap is gone.
//!
//! Times are physics (sim) seconds so slow software rendering cannot make
//! the raider outrun the car. Movement and terrain live in `main.rs`.

/// Sim seconds after the depot claim before the raider shows up.
pub const AMBUSH_DELAY_SECS: f32 = 4.0;
/// The raider appears this far behind the car.
pub const SPAWN_BEHIND: f32 = 16.0;
/// Closing speed (m/s) while running the car down from behind. Below
/// `RAM_CLOSING_MIN`, so a parked hero gets robbed, not credited a ram.
pub const AMBUSH_SPEED: f32 = 7.0;
/// The raider gives up an ambush it cannot land in this long.
pub const AMBUSH_GIVE_UP_SECS: f32 = 25.0;
/// Contact distance for steals, rams and sideswipes.
pub const CONTACT_RADIUS: f32 = 5.0;
/// Relative closing speed (m/s) that counts as a ram. Matches the vandal
/// chase's scrap-hit threshold (`VANDAL_RAM_CLOSING_MIN`).
pub const RAM_CLOSING_MIN: f32 = 8.0;
/// After a steal or sideswipe the raider dashes for this long...
pub const HEAD_START_SECS: f32 = 4.0;
pub const DASH_SPEED: f32 = 6.0;
/// ...then crawls under the scrap load, slower than Ash-Runner (~3 m/s).
pub const FLEE_SPEED: f32 = 2.2;
/// Hero this close (after the head start): the raider turns and charges,
/// so a hero who keeps on its tail gets a joust instead of a long crawl.
pub const TURN_RANGE: f32 = 24.0;
pub const CHARGE_SPEED: f32 = 7.5;
/// Holed up with the hero still this close: it comes back to finish the
/// job (a hero further off makes it run on; see `main.rs`).
pub const RETURN_RANGE: f32 = 45.0;
/// A charge that misses for this long turns back into running.
pub const CHARGE_SECS: f32 = 5.0;
/// No second steal / sideswipe within this long of the last contact.
pub const CONTACT_COOLDOWN_SECS: f32 = 3.0;
/// Further than this from the hero for `ESCAPE_SECS`: the raider escapes.
pub const ESCAPE_DISTANCE: f32 = 120.0;
pub const ESCAPE_SECS: f32 = 5.0;
/// Hard limit on a chase, however close the hero keeps.
pub const ESCAPE_TIMER_SECS: f32 = 90.0;
/// Hull a sideswipe chips.
pub const SIDESWIPE_HULL_CHIP: f32 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    Idle,
    /// Armed by the depot claim; ambushes at `until`.
    Waiting {
        until: f32,
    },
    /// Running the car down from behind.
    Ambush,
    /// Holding the scrap and running along a climbable flee route.
    Fleeing,
    /// Holding the scrap and charging the hero.
    Charging,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Spawn behind the car and start closing.
    Ambush,
    /// Took the scrap: plan a flee route.
    Stole,
    /// Met nose-first before it could grab anything.
    DrivenOff,
    /// Turned to charge the hero.
    Turned,
    /// Charge connected without a ram: hull chip, run again.
    Sideswiped,
    /// Scrap back, by ram or spike.
    Recovered { spiked: bool },
    /// Got away: the scrap is lost.
    Escaped,
    /// Never caught the car.
    LostTrail,
}

/// What the raider knows each tick.
pub struct Senses {
    pub now: f32,
    /// Hero ↔ raider distance.
    pub distance: f32,
    /// Hero velocity minus raider velocity, along hero → raider (m/s).
    pub closing: f32,
    /// A spike hit the raider this tick (range checked by the caller).
    pub spiked: bool,
    /// At the end of its flee route (holed up in a hideout).
    pub holed_up: bool,
}

pub struct Raider {
    pub phase: Phase,
    since: f32,
    stole_at: f32,
    last_contact: f32,
    far_since: Option<f32>,
}

impl Default for Raider {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            since: 0.0,
            stole_at: 0.0,
            last_contact: f32::NEG_INFINITY,
            far_since: None,
        }
    }
}

impl Raider {
    /// Depot claimed: ambush after the delay.
    pub fn arm(&mut self, now: f32) {
        *self = Self {
            phase: Phase::Waiting {
                until: now + AMBUSH_DELAY_SECS,
            },
            since: now,
            ..Self::default()
        };
    }

    /// Stand down (haul delivered, run reset).
    pub fn cancel(&mut self) {
        self.phase = Phase::Done;
    }

    pub fn has_scrap(&self) -> bool {
        matches!(self.phase, Phase::Fleeing | Phase::Charging)
    }

    /// Armed or on the field: the vandal contact timer holds off meanwhile.
    pub fn in_play(&self) -> bool {
        !matches!(self.phase, Phase::Idle | Phase::Done)
    }

    pub fn visible(&self) -> bool {
        matches!(self.phase, Phase::Ambush | Phase::Fleeing | Phase::Charging)
    }

    /// Ground speed for the current phase.
    pub fn speed(&self, now: f32) -> f32 {
        match self.phase {
            Phase::Ambush => AMBUSH_SPEED,
            Phase::Fleeing if now - self.last_contact < HEAD_START_SECS => DASH_SPEED,
            Phase::Fleeing => FLEE_SPEED,
            Phase::Charging => CHARGE_SPEED,
            _ => 0.0,
        }
    }

    fn enter(&mut self, phase: Phase, now: f32) {
        self.phase = phase;
        self.since = now;
    }

    pub fn decide(&mut self, s: &Senses) -> Option<Event> {
        let touching = s.distance <= CONTACT_RADIUS;
        let rammed = touching && s.closing >= RAM_CLOSING_MIN;
        let cooled = s.now - self.last_contact >= CONTACT_COOLDOWN_SECS;
        match self.phase {
            Phase::Idle | Phase::Done => None,
            Phase::Waiting { until } => (s.now >= until).then(|| {
                self.enter(Phase::Ambush, s.now);
                Event::Ambush
            }),
            Phase::Ambush => {
                if rammed {
                    self.enter(Phase::Done, s.now);
                    Some(Event::DrivenOff)
                } else if touching {
                    self.enter(Phase::Fleeing, s.now);
                    self.stole_at = s.now;
                    self.last_contact = s.now;
                    Some(Event::Stole)
                } else if s.now - self.since >= AMBUSH_GIVE_UP_SECS {
                    self.enter(Phase::Done, s.now);
                    Some(Event::LostTrail)
                } else {
                    None
                }
            }
            Phase::Fleeing | Phase::Charging => {
                if s.spiked || rammed {
                    self.enter(Phase::Done, s.now);
                    return Some(Event::Recovered { spiked: s.spiked });
                }
                if s.distance > ESCAPE_DISTANCE {
                    let far = *self.far_since.get_or_insert(s.now);
                    if s.now - far >= ESCAPE_SECS {
                        self.enter(Phase::Done, s.now);
                        return Some(Event::Escaped);
                    }
                } else {
                    self.far_since = None;
                }
                if s.now - self.stole_at >= ESCAPE_TIMER_SECS {
                    self.enter(Phase::Done, s.now);
                    return Some(Event::Escaped);
                }
                match self.phase {
                    Phase::Charging if touching && cooled => {
                        self.last_contact = s.now;
                        self.enter(Phase::Fleeing, s.now);
                        Some(Event::Sideswiped)
                    }
                    Phase::Charging if s.now - self.since >= CHARGE_SECS => {
                        self.enter(Phase::Fleeing, s.now);
                        None
                    }
                    Phase::Fleeing
                        if (s.distance <= TURN_RANGE
                            || (s.holed_up && s.distance <= RETURN_RANGE))
                            && s.now - self.last_contact >= HEAD_START_SECS =>
                    {
                        self.enter(Phase::Charging, s.now);
                        Some(Event::Turned)
                    }
                    _ => None,
                }
            }
        }
    }
}

/// Radio when the raider shows up behind Ash-Runner.
pub const RADIO_AMBUSH: &[&str] = &[
    "Dust plume on your six, Ash-Runner — a Rustjaw raider is gunning for the haul!",
    "Net: lone raider rig, acid-green running lights. It wants your scrap, not your hull.",
];
pub const RADIO_STOLE: &[&str] = &[
    "Raider hooked the scrap and bolted! Run it down — ram it or spike it.",
    "They cut the cargo net, Ash-Runner! Green lights, heading for the dunes.",
];
pub const RADIO_DRIVEN_OFF: &[&str] =
    &["Nose to nose and it flinched! Raider swerves off empty-handed."];
pub const RADIO_TURNED: &[&str] =
    &["Raider's doubling back at you — meet it head-on and hit hard!"];
pub const RADIO_SIDESWIPE: &[&str] =
    &["Sideswipe! It clipped you and ran. Line up and take it nose-first."];
pub const RADIO_RECOVERED: &[&str] = &[
    "Scrap back aboard! The raider limps off with nothing. Ridge is still yours.",
    "Haul recovered — Rustjaw learns the heroes bite back.",
];
pub const RADIO_ESCAPED: &[&str] =
    &["Raider vanished into the dunes with the haul. Back to the depot, Ash-Runner."];
pub const RADIO_LOST_TRAIL: &[&str] = &["Raider lost your dust. Keep hauling."];

#[cfg(test)]
mod tests {
    use super::*;

    fn senses(now: f32, distance: f32, closing: f32) -> Senses {
        Senses {
            now,
            distance,
            closing,
            spiked: false,
            holed_up: false,
        }
    }

    fn holding(now: f32) -> Raider {
        let mut r = Raider::default();
        r.arm(0.0);
        assert_eq!(r.decide(&senses(AMBUSH_DELAY_SECS, 24.0, 3.0)), Some(Event::Ambush));
        assert_eq!(r.decide(&senses(now, 3.0, 3.0)), Some(Event::Stole));
        r
    }

    #[test]
    fn ambush_waits_then_steals_on_a_soft_touch() {
        let mut r = Raider::default();
        assert_eq!(r.decide(&senses(0.0, 1.0, 0.0)), None);
        r.arm(10.0);
        assert!(r.in_play() && !r.visible());
        let t = 10.0 + AMBUSH_DELAY_SECS;
        assert_eq!(r.decide(&senses(t - 0.1, 30.0, 0.0)), None);
        assert_eq!(r.decide(&senses(t, 30.0, 0.0)), Some(Event::Ambush));
        assert_eq!(r.speed(t), AMBUSH_SPEED);
        assert_eq!(r.decide(&senses(t + 1.0, 10.0, 4.0)), None);
        // From behind: hero pulls away at 3, raider closes at 7 → 4 m/s.
        assert_eq!(r.decide(&senses(t + 2.0, 4.0, 4.0)), Some(Event::Stole));
        assert!(r.has_scrap());
        assert_eq!(r.speed(t + 2.5), DASH_SPEED);
        assert_eq!(r.speed(t + 2.0 + HEAD_START_SECS), FLEE_SPEED);
    }

    #[test]
    fn a_parked_hero_never_counts_as_ramming() {
        assert!(AMBUSH_SPEED < RAM_CLOSING_MIN);
        assert!(CHARGE_SPEED < RAM_CLOSING_MIN);
        // ...but driving into it at even 1 m/s does.
        assert!(CHARGE_SPEED + 1.0 >= RAM_CLOSING_MIN);
        assert!(FLEE_SPEED < 3.0);
        assert_eq!(RAM_CLOSING_MIN, crate::VANDAL_RAM_CLOSING_MIN);
    }

    #[test]
    fn meeting_the_ambush_nose_first_drives_it_off() {
        let mut r = Raider::default();
        r.arm(0.0);
        r.decide(&senses(AMBUSH_DELAY_SECS, 24.0, 0.0));
        assert_eq!(r.decide(&senses(7.0, 4.0, RAM_CLOSING_MIN)), Some(Event::DrivenOff));
        assert!(!r.in_play());
    }

    #[test]
    fn unlanded_ambush_gives_up() {
        let mut r = Raider::default();
        r.arm(0.0);
        r.decide(&senses(AMBUSH_DELAY_SECS, 24.0, 0.0));
        let late = AMBUSH_DELAY_SECS + AMBUSH_GIVE_UP_SECS;
        assert_eq!(r.decide(&senses(late, 30.0, 0.0)), Some(Event::LostTrail));
    }

    #[test]
    fn closing_in_after_the_head_start_makes_it_charge_and_a_ram_recovers() {
        let mut r = holding(10.0);
        // Too soon after the steal: keeps dashing even when close.
        assert_eq!(r.decide(&senses(12.0, 8.0, 1.0)), None);
        assert_eq!(r.phase, Phase::Fleeing);
        assert_eq!(
            r.decide(&senses(10.0 + HEAD_START_SECS, TURN_RANGE, 1.0)),
            Some(Event::Turned)
        );
        assert_eq!(r.speed(15.0), CHARGE_SPEED);
        // Hero at 3 m/s into a 7.5 m/s charge: 10.5 m/s closing.
        assert_eq!(
            r.decide(&senses(15.0, 4.0, 9.0)),
            Some(Event::Recovered { spiked: false })
        );
        assert!(!r.has_scrap());
    }

    #[test]
    fn soft_contact_in_a_charge_is_a_sideswipe_and_a_missed_charge_runs_again() {
        let mut r = holding(0.0);
        r.decide(&senses(HEAD_START_SECS, 10.0, 0.0));
        assert_eq!(r.phase, Phase::Charging);
        assert_eq!(r.decide(&senses(5.0, 4.0, 6.0)), Some(Event::Sideswiped));
        assert_eq!(r.phase, Phase::Fleeing);
        assert_eq!(r.speed(5.5), DASH_SPEED);
        // A fresh charge that never connects turns back into running.
        assert_eq!(r.decide(&senses(5.0 + HEAD_START_SECS, 10.0, 0.0)), Some(Event::Turned));
        let missed = 5.0 + HEAD_START_SECS + CHARGE_SECS;
        assert_eq!(r.decide(&senses(missed, 20.0, 0.0)), None);
        assert_eq!(r.phase, Phase::Fleeing);
    }

    #[test]
    fn a_holed_up_raider_comes_back_for_a_nearby_hero_only() {
        let mut r = holding(0.0);
        let t = HEAD_START_SECS + 1.0;
        let hideout = |distance| Senses {
            holed_up: true,
            ..senses(t, distance, 0.0)
        };
        assert_eq!(r.decide(&senses(t, 40.0, 0.0)), None);
        assert_eq!(r.decide(&hideout(RETURN_RANGE + 1.0)), None);
        assert_eq!(r.decide(&hideout(RETURN_RANGE)), Some(Event::Turned));
    }

    #[test]
    fn a_spike_recovers_from_any_range_the_caller_allows() {
        let mut r = holding(0.0);
        let hit = Senses {
            spiked: true,
            ..senses(1.0, 18.0, 0.0)
        };
        assert_eq!(r.decide(&hit), Some(Event::Recovered { spiked: true }));
    }

    #[test]
    fn staying_far_or_chasing_too_long_loses_the_scrap() {
        let mut r = holding(0.0);
        assert_eq!(r.decide(&senses(10.0, ESCAPE_DISTANCE + 1.0, 0.0)), None);
        // Coming back within range resets the escape clock.
        assert_eq!(r.decide(&senses(12.0, 60.0, 0.0)), None);
        assert_eq!(r.decide(&senses(13.0, ESCAPE_DISTANCE + 1.0, 0.0)), None);
        assert_eq!(
            r.decide(&senses(13.0 + ESCAPE_SECS, ESCAPE_DISTANCE + 5.0, 0.0)),
            Some(Event::Escaped)
        );
        let mut r = holding(0.0);
        assert_eq!(r.decide(&senses(ESCAPE_TIMER_SECS - 1.0, 40.0, 0.0)), None);
        assert_eq!(r.decide(&senses(ESCAPE_TIMER_SECS, 40.0, 0.0)), Some(Event::Escaped));
        assert!(!r.in_play());
    }
}
