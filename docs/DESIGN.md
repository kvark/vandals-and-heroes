# Vandals and Heroes — design north star

**Original vehicular combat RPG set in the Vangers universe.**

Sibling to [`vange-rs`](https://github.com/kvark/vange-rs) (the 1998 remake), not a clone of the original game.

Steer toward:

- Car-as-character
- Wasteland lore
- Heroes vs vandals

Shared GameDev baseline (stacks, rooms, north stars): https://hackmd.io/s/HkMqq2btze

Playable beat on mainline: vandal contact chase (ram the red chase proxy), then a cyan scrap-depot beacon run (heroes stash), then a violet ridge-cache climb. Ash-Runner hull integrity chips on vandal bumps, repairs at the depot, soft-fails at zero. Scrap depot delivery forges one scrap-spike charge (F) for a hard stun / knockback on the chase; ridge claim rewards +1 spike if empty else a brief motor boost and increments runs.

Raider-ambush slice (one line per beat):

- HUD: the status distance/bearing points at the next waypoint of the climbable beacon route (the one the autopilot drives) and shows route metres left; straying >12 m re-plans.
- First contact is a lesson: 8 hull per bump every 3.5 s, capped at 30, so sitting through it leaves ~70 hull; later contacts bump 12 every 2.5 s.
- Raider ambush: 4 s into the scrap haul to the ridge an acid-green raider closes from behind (no ridge claim with it on your tail); a soft touch steals the scrap ("raider took the scrap · Nm · bearing"), it dashes then crawls along climbable ground and turns to charge when you close within 24 m (or from its hideout within 45 m). Ram it head-on (relative closing ≥ 8 m/s) or spike it (F ≤ 20 m) to recover the scrap and resume the ridge; >120 m for 5 s or 90 s total and it escapes, the scrap is lost and the run falls back to the depot.
- Reputation: a persistent heroes-vs-vandals score ("rep +N"): +3 run, +2 scrap recovered, +1 vandal ram, −3 scrap lost, −2 hull breach; saved to the platform data dir natively (VH_REPUTATION_FILE overrides) and localStorage on web.
- Autopilot (`VH_AUTOPILOT=1` / `?autopilot=1`) chases a scrap-holding raider along re-planned climbable routes and rams its charge with turbo.
