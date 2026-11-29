//! Fighter state.

use crate::input::InputBuffer;
use crate::moves::{MoveId, Posture, Rect};

// 500 units == 60 px == 30 terminal rows (see tools/gen_sprites.py)
pub const HALF_W: i32 = 95;
pub const PUSH_HALF_W: i32 = 75;
pub const STAND_H: i32 = 500;
pub const CROUCH_H: i32 = 340;
pub const AIR_H: i32 = 420;

pub const WALK_F: i32 = 13;
pub const WALK_B: i32 = 10;
pub const JUMP_VX: i32 = 20;
pub const JUMP_VY: i32 = 52;
pub const GRAVITY: i32 = 3;
pub const PREJUMP: u16 = 4;
pub const KNOCKDOWN: u16 = 48;
pub const MAX_METER: i32 = 300;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Stand,
    Crouch,
    WalkF,
    WalkB,
    /// Proximity guard pose (holding back while threatened).
    Guard { crouch: bool },
    PreJump { f: u16, dir: i32 },
    Jump,
    Land { f: u16 },
    Attack { mv: MoveId, f: u16 },
    /// Helpless fall after an airborne special finishes.
    Falling { rec: u16 },
    Hitstun { f: u16, crouch: bool },
    Blockstun { f: u16, crouch: bool },
    /// Knocked into the air. `kd` = will be knocked down on landing.
    AirHit { kd: bool },
    Knockdown { f: u16 },
    Throwing { f: u16, back: bool },
    Thrown { f: u16 },
    Ko,
    Win,
}

impl Action {
    pub const CATEGORIES: usize = 18;
    pub fn category(&self) -> usize {
        use Action::*;
        match self {
            Stand => 0,
            Crouch => 1,
            WalkF => 2,
            WalkB => 3,
            Guard { .. } => 4,
            PreJump { .. } => 5,
            Jump => 6,
            Land { .. } => 7,
            Attack { .. } => 8,
            Falling { .. } => 9,
            Hitstun { .. } => 10,
            Blockstun { .. } => 11,
            AirHit { .. } => 12,
            Knockdown { .. } => 13,
            Throwing { .. } => 14,
            Thrown { .. } => 15,
            Ko => 16,
            Win => 17,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Fighter {
    pub x: i32,
    pub y: i32,
    pub vx: i32,
    pub vy: i32,
    /// +1 = facing right, -1 = facing left.
    pub facing: i32,
    pub health: i32,
    pub meter: i32,
    pub action: Action,
    /// Frames spent in the current action (for animation / observations).
    pub action_age: u32,
    /// Hitstop / superflash freeze.
    pub freeze: u16,
    pub invuln: u16,
    pub throw_invuln: u16,
    /// Pushback velocity, decays by 1 per frame.
    pub slide: i32,
    /// Current move has hit or been blocked (enables cancels).
    pub contact: bool,
    pub hits_done: u8,
    pub next_hit_f: u16,
    /// Already used an air normal during this jump.
    pub air_attacked: bool,
    /// Consecutive hits taken in the current combo.
    pub combo: u32,
    pub combo_damage: i32,
    pub buf: InputBuffer,
}

impl Fighter {
    pub fn new(x: i32, facing: i32, health: i32) -> Fighter {
        Fighter {
            x,
            y: 0,
            vx: 0,
            vy: 0,
            facing,
            health,
            meter: 0,
            action: Action::Stand,
            action_age: 0,
            freeze: 0,
            invuln: 0,
            throw_invuln: 0,
            slide: 0,
            contact: false,
            hits_done: 0,
            next_hit_f: 0,
            air_attacked: false,
            combo: 0,
            combo_damage: 0,
            buf: InputBuffer::default(),
        }
    }

    pub fn set(&mut self, a: Action) {
        if std::mem::discriminant(&a) != std::mem::discriminant(&self.action) {
            self.action_age = 0;
        }
        if let Action::Attack { .. } = a {
            self.action_age = 0;
            self.contact = false;
            self.hits_done = 0;
            self.next_hit_f = 0;
        }
        self.action = a;
    }

    pub fn airborne(&self) -> bool {
        self.y > 0 || self.vy > 0
    }

    pub fn crouching(&self) -> bool {
        use Action::*;
        match self.action {
            Crouch | Guard { crouch: true } | Hitstun { crouch: true, .. } | Blockstun { crouch: true, .. } => true,
            PreJump { .. } | Land { .. } => true,
            Attack { mv, .. } => mv.data().posture == Posture::Crouch,
            _ => false,
        }
    }

    /// Neutral = free to walk, jump, attack.
    pub fn neutral(&self) -> bool {
        matches!(self.action, Action::Stand | Action::Crouch | Action::WalkF | Action::WalkB | Action::Guard { .. })
    }

    pub fn in_hitstun(&self) -> bool {
        matches!(self.action, Action::Hitstun { .. } | Action::AirHit { .. })
    }

    pub fn current_move(&self) -> Option<(MoveId, u16)> {
        match self.action {
            Action::Attack { mv, f } => Some((mv, f)),
            _ => None,
        }
    }

    /// World-space hurtboxes (body + extended limb during attacks).
    pub fn hurtboxes(&self) -> Vec<Rect> {
        use Action::*;
        if self.invuln > 0 {
            return vec![];
        }
        match self.action {
            Knockdown { .. } | Thrown { .. } | Throwing { .. } | Ko | Win => return vec![],
            _ => {}
        }
        let h = if self.airborne() {
            AIR_H
        } else if self.crouching() {
            CROUCH_H
        } else {
            STAND_H
        };
        let body = Rect::new(-HALF_W, HALF_W, 0, h).to_world(self.x, self.y, self.facing);
        let mut v = vec![body];
        if let Attack { mv, f } = self.action {
            let d = mv.data();
            if d.projectile.is_none() && d.kind == crate::moves::Kind::Normal && f >= d.startup {
                let hb = d.hitbox;
                let limb = Rect::new(hb.x0, hb.x1 - 60, hb.y0, hb.y1);
                v.push(limb.to_world(self.x, self.y, self.facing));
            }
        }
        v
    }

    /// World-space active hitbox, if the current move can hit this frame.
    pub fn hitbox(&self) -> Option<Rect> {
        let (mv, f) = self.current_move()?;
        let d = mv.data();
        if !d.is_active(f) || self.hits_done >= d.hits || f < self.next_hit_f {
            return None;
        }
        Some(d.hitbox.to_world(self.x, self.y, self.facing))
    }

    pub fn pushbox(&self) -> Option<Rect> {
        use Action::*;
        match self.action {
            Thrown { .. } | Throwing { .. } | Ko => return None,
            _ => {}
        }
        let h = if self.airborne() {
            380
        } else if self.crouching() || matches!(self.action, Knockdown { .. }) {
            CROUCH_H
        } else {
            460
        };
        Some(Rect::new(-PUSH_HALF_W, PUSH_HALF_W, 0, h).to_world(self.x, self.y, 1))
    }

    pub fn add_meter(&mut self, m: i32) {
        self.meter = (self.meter + m).clamp(0, MAX_METER);
    }
}
