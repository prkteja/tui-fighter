//! Minimal RL-style wrapper around `Game`.
//!
//! * Action space: `Input::DISCRETE_ACTIONS` (63) discrete actions per player,
//!   interpreted *relative to the fighter's facing* (forward/back).
//! * Observation: `OBS_SIZE` f32s from each player's own perspective
//!   (self first, then opponent), x-coordinates mirrored so "forward" is +x.
//! * Reward: (damage dealt - damage taken) / max_health, +1 / -1 on round win/loss.

use crate::fighter::{Action, Fighter, MAX_METER};
use crate::game::{ARENA_W, Config, Event, Game, Phase};
use crate::input::Input;
use crate::moves::MoveId;

const FIGHTER_FEATS: usize = 14 + Action::CATEGORIES + MoveId::COUNT;
pub const OBS_SIZE: usize = 2 * FIGHTER_FEATS + 8 + 4;

pub struct StepResult {
    pub obs: [Vec<f32>; 2],
    pub reward: [f32; 2],
    pub done: bool,
}

pub struct Env {
    pub game: Game,
    /// Repeat each action for this many frames (frame skip).
    pub frame_skip: u32,
}

impl Env {
    pub fn new(cfg: Config, frame_skip: u32) -> Env {
        Env { game: Game::new(cfg), frame_skip: frame_skip.max(1) }
    }

    pub fn reset(&mut self) -> [Vec<f32>; 2] {
        self.game.reset();
        [observe(&self.game, 0), observe(&self.game, 1)]
    }

    pub fn step_discrete(&mut self, a: [usize; 2]) -> StepResult {
        // Facing can change mid frame-skip, so actions are re-resolved each frame.
        let mut total = [0f32; 2];
        let mut done = false;
        for _ in 0..self.frame_skip {
            let inputs = [
                Input::from_discrete(a[0], self.game.fighters[0].facing),
                Input::from_discrete(a[1], self.game.fighters[1].facing),
            ];
            let r = self.step_frame(inputs);
            total[0] += r[0];
            total[1] += r[1];
            if self.game.done() {
                done = true;
                break;
            }
        }
        StepResult { obs: [observe(&self.game, 0), observe(&self.game, 1)], reward: total, done }
    }

    /// Step one frame with raw inputs, returning per-player reward.
    pub fn step_frame(&mut self, inputs: [Input; 2]) -> [f32; 2] {
        let max = self.game.cfg.max_health as f32;
        let mut r = [0f32; 2];
        for e in self.game.step(inputs) {
            match *e {
                Event::Hit { attacker, damage, .. } => {
                    r[attacker] += damage as f32 / max;
                    r[1 - attacker] -= damage as f32 / max;
                }
                Event::Block { attacker, chip } => {
                    r[attacker] += chip as f32 / max;
                    r[1 - attacker] -= chip as f32 / max;
                }
                Event::Throw { attacker } => {
                    let d = crate::moves::THROW_DAMAGE as f32 / max;
                    r[attacker] += d;
                    r[1 - attacker] -= d;
                }
                Event::RoundEnd { winner: Some(w), .. } => {
                    r[w] += 1.0;
                    r[1 - w] -= 1.0;
                }
                _ => {}
            }
        }
        r
    }
}

fn fighter_feats(out: &mut Vec<f32>, f: &Fighter, mirror: bool, max_health: i32) {
    let x = if mirror { ARENA_W - f.x } else { f.x };
    let s = if mirror { -1.0 } else { 1.0 };
    out.push(x as f32 / ARENA_W as f32);
    out.push(f.y as f32 / 1000.0);
    out.push(s * f.vx as f32 / 100.0);
    out.push(f.vy as f32 / 100.0);
    out.push(s * f.facing as f32);
    out.push(f.health as f32 / max_health as f32);
    out.push(f.meter as f32 / MAX_METER as f32);
    out.push((f.meter / 100) as f32 / 3.0);
    out.push((f.action_age.min(120)) as f32 / 120.0);
    out.push(f.freeze as f32 / 30.0);
    out.push((f.invuln > 0) as u8 as f32);
    out.push(f.combo.min(20) as f32 / 20.0);
    // attack phase: startup / active / recovery fraction
    let (phase, frac) = match f.current_move() {
        Some((mv, n)) => {
            let d = mv.data();
            let ph = if n < d.startup { 0.0 } else if n < d.startup + d.active { 0.5 } else { 1.0 };
            (ph, n as f32 / d.total() as f32)
        }
        None => (-1.0, 0.0),
    };
    out.push(phase);
    out.push(frac);
    let mut cat = [0f32; Action::CATEGORIES];
    cat[f.action.category()] = 1.0;
    out.extend_from_slice(&cat);
    let mut mv = [0f32; MoveId::COUNT];
    if let Some((m, _)) = f.current_move() {
        mv[m.index()] = 1.0;
    }
    out.extend_from_slice(&mv);
}

/// Observation vector from player `p`'s perspective.
pub fn observe(g: &Game, p: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(OBS_SIZE);
    let me = &g.fighters[p];
    let op = &g.fighters[1 - p];
    // Mirror so that "self is on the left" is not assumed, but make P2's view
    // symmetric to P1's: mirror the world for player 1.
    let mirror = p == 1;
    fighter_feats(&mut out, me, mirror, g.cfg.max_health);
    fighter_feats(&mut out, op, mirror, g.cfg.max_health);
    let s = if mirror { -1.0 } else { 1.0 };
    out.push(s * (op.x - me.x) as f32 / ARENA_W as f32);
    out.push((op.y - me.y) as f32 / 1000.0);
    // nearest enemy projectile and own projectile presence
    let enemy = g.projectiles.iter().filter(|pr| pr.owner != p).min_by_key(|pr| (pr.x - me.x).abs());
    match enemy {
        Some(pr) => {
            out.push(1.0);
            out.push(s * (pr.x - me.x) as f32 / ARENA_W as f32);
            out.push(s * pr.vx as f32 / 100.0);
            out.push(pr.hits_left as f32 / 7.0);
        }
        None => out.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]),
    }
    out.push(g.projectiles.iter().any(|pr| pr.owner == p) as u8 as f32);
    out.push(g.timer as f32 / g.cfg.round_frames.max(1) as f32);
    out.push(g.wins[p] as f32 / g.cfg.rounds_to_win as f32);
    out.push(g.wins[1 - p] as f32 / g.cfg.rounds_to_win as f32);
    out.push((g.phase == Phase::Fight) as u8 as f32);
    out.push(g.flash as f32 / 30.0);
    debug_assert_eq!(out.len(), OBS_SIZE);
    out
}
