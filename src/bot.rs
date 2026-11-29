//! A simple scripted CPU opponent. Deterministic given its seed.
//! Useful for solo play-testing and as a baseline opponent for RL.

use std::collections::VecDeque;

use crate::fighter::Action;
use crate::game::{Game, Phase};
use crate::input::{self, Input};
use crate::moves::Guard;

pub struct Bot {
    rng: u64,
    plan: VecDeque<(u8, u16)>,
    /// 0 = easy, 1 = normal, 2 = hard. Affects reaction rates.
    pub level: u8,
}

impl Bot {
    pub fn new(seed: u64, level: u8) -> Bot {
        Bot { rng: seed.max(1).wrapping_mul(0x9E3779B97F4A7C15) | 1, plan: VecDeque::new(), level }
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    fn hold(&mut self, dir: u8, btn: u16, frames: usize) {
        for _ in 0..frames {
            self.plan.push_back((dir, btn));
        }
    }

    fn press(&mut self, dir: u8, btn: u16) {
        self.plan.push_back((dir, btn));
    }

    fn qcf(&mut self, btn: u16) {
        self.hold(2, 0, 2);
        self.hold(3, 0, 2);
        self.press(6, btn);
    }

    fn dp(&mut self, btn: u16) {
        self.hold(6, 0, 2);
        self.hold(2, 0, 2);
        self.press(3, btn);
    }

    pub fn act(&mut self, g: &Game, p: usize) -> Input {
        let me = &g.fighters[p];
        let op = &g.fighters[1 - p];
        if g.phase != Phase::Fight {
            self.plan.clear();
            return Input::NONE;
        }
        let react = [0.3, 0.55, 0.8][self.level.min(2) as usize];
        let dist = (op.x - me.x).abs();

        // Interrupt a (non-attacking) plan to block when something is coming.
        let opp_attacking = op.current_move().map(|(mv, f)| f < mv.data().startup + mv.data().active).unwrap_or(false) && dist < 600;
        if opp_attacking && me.neutral() && !self.plan.is_empty() && self.plan.iter().all(|&(_, b)| b == 0) && self.rand() < react * 0.5 {
            self.plan.clear();
        }

        // Punish whiffed / unsafe recovery.
        let recovering = match op.action {
            Action::Falling { .. } => true,
            Action::Land { f } => f > 6,
            Action::Attack { mv, f } => {
                let d = mv.data();
                f >= d.startup + d.active && d.total() - f > 10 && !op.contact
            }
            _ => false,
        };
        if recovering && me.neutral() && dist < 420 && self.rand() < react {
            self.plan.clear();
            if self.rand() < 0.5 {
                self.press(2, input::MK);
                self.hold(2, 0, 5);
                self.hold(3, 0, 2);
                self.press(6, input::HP);
            } else {
                self.press(5, input::MP);
                self.hold(5, 0, 11);
                self.press(5, input::HP);
            }
        }

        if let Some((d, b)) = self.plan.pop_front() {
            return Input::from_numpad(d, b, me.facing);
        }
        let r = self.rand();

        // Keep blocking while in blockstun; occasionally Alpha Counter.
        if let Action::Blockstun { crouch, .. } = me.action {
            if me.meter >= 100 && r < 0.08 * (self.level as f32 + 1.0) {
                self.hold(4, 0, 1);
                self.hold(1, 0, 1);
                self.press(2, input::HP);
                return Input::NONE;
            }
            return Input::from_numpad(if crouch { 1 } else { 4 }, 0, me.facing);
        }

        // Anti-air.
        if op.airborne() && matches!(op.action, Action::Jump | Action::Attack { .. }) && dist < 800 && (op.vx * (me.x - op.x)) > 0 {
            if r < react * 0.6 {
                self.dp(input::HP);
                return Input::NONE;
            } else if r < react {
                self.hold(4, 0, 14);
                return Input::NONE;
            }
        }

        // Defend against incoming attacks / projectiles.
        let incoming_proj = g
            .projectiles
            .iter()
            .any(|pr| pr.owner != p && (pr.x - me.x).abs() < 1300 && (me.x - pr.x).signum() == pr.vx.signum());
        if (incoming_proj || opp_attacking) && self.rand() < react {
            if incoming_proj && dist > 1000 && self.rand() < 0.3 {
                self.hold(9, 0, 15);
                self.press(5, input::HK);
                return Input::NONE;
            }
            // Crouch-block by default; stand only against overheads / jump-ins.
            let overhead = op.airborne() || op.current_move().map(|(mv, _)| mv.data().guard == Guard::Overhead).unwrap_or(false);
            self.hold(if overhead { 4 } else { 1 }, 0, 10);
            return Input::NONE;
        }

        if !me.neutral() {
            return Input::NONE;
        }

        if dist > 1300 {
            if me.meter >= 100 && r < 0.08 {
                self.qcf(0);
                self.qcf(input::HP);
            } else if r < 0.35 && !g.projectiles.iter().any(|pr| pr.owner == p) {
                let s = [input::LP, input::MP, input::HP][(self.rand() * 3.0) as usize % 3];
                self.qcf(s);
                self.hold(5, 0, 10);
            } else if r < 0.85 {
                self.hold(6, 0, 15);
            } else {
                self.hold(9, 0, 17);
                self.press(5, input::HK);
            }
        } else if dist > 420 {
            if r < 0.45 {
                self.hold(6, 0, 12);
            } else if r < 0.6 && !g.projectiles.iter().any(|pr| pr.owner == p) {
                self.qcf(input::MP);
                self.hold(5, 0, 8);
            } else if r < 0.75 {
                self.hold(9, 0, 15);
                self.press(5, input::HK);
            } else if r < 0.85 {
                self.press(2, input::MK);
                self.hold(2, 0, 12);
            } else {
                self.hold(4, 0, 15);
            }
        } else {
            let pick = self.rand();
            if r < 0.25 {
                // light -> medium -> heavy chain
                self.press(5, input::LP);
                self.hold(5, 0, 8);
                self.press(5, input::MP);
                self.hold(5, 0, 11);
                self.press(5, input::HP);
                self.hold(5, 0, 12);
            } else if r < 0.45 {
                // low forward xx fireball
                self.press(2, input::MK);
                self.hold(2, 0, 5);
                self.hold(3, 0, 2);
                self.press(6, input::HP);
                self.hold(5, 0, 10);
            } else if r < 0.58 && dist < 230 {
                self.press(6, input::HP);
            } else if r < 0.68 {
                self.press(2, input::HK);
                self.hold(2, 0, 20);
            } else if r < 0.78 {
                self.hold(if pick < 0.5 { 1 } else { 4 }, 0, 14);
            } else if r < 0.86 {
                self.hold(2, 0, 1);
                self.hold(1, 0, 2);
                self.press(4, input::MK);
                self.hold(5, 0, 10);
            } else if r < 0.92 {
                self.hold(4, 0, 18);
            } else {
                self.press(2, input::LK);
                self.hold(2, 0, 6);
                self.press(2, input::LK);
                self.hold(2, 0, 8);
            }
        }
        Input::NONE
    }
}
