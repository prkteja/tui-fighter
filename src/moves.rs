//! Move list and frame data.
//!
//! Units: 100 world units = 1 terminal column horizontally / 1 row vertically.
//! Hitboxes are relative to the fighter: `x` is measured *forward* from the
//! fighter's center, `y` upward from the fighter's feet.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x0: i32,
    pub x1: i32,
    pub y0: i32,
    pub y1: i32,
}

impl Rect {
    pub const fn new(x0: i32, x1: i32, y0: i32, y1: i32) -> Rect {
        Rect { x0, x1, y0, y1 }
    }
    pub fn intersects(&self, o: &Rect) -> bool {
        self.x0 < o.x1 && o.x0 < self.x1 && self.y0 < o.y1 && o.y0 < self.y1
    }
    /// Convert a facing-relative rect to world space.
    pub fn to_world(&self, x: i32, y: i32, facing: i32) -> Rect {
        let (a, b) = (x + self.x0 * facing, x + self.x1 * facing);
        Rect { x0: a.min(b), x1: a.max(b), y0: y + self.y0, y1: y + self.y1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guard {
    /// Blockable standing or crouching.
    Mid,
    /// Must be blocked crouching.
    Low,
    /// Must be blocked standing (jump-ins).
    Overhead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Special,
    Super,
    Throw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Posture {
    Stand,
    Crouch,
    Air,
}

#[derive(Clone, Copy, Debug)]
pub struct ProjSpec {
    pub speed: i32,
    pub half_w: i32,
    pub y0: i32,
    pub y1: i32,
    pub hits: u8,
    pub super_: bool,
}

/// Static description of one move.
#[derive(Clone, Copy, Debug)]
pub struct MoveData {
    pub name: &'static str,
    pub startup: u16,
    pub active: u16,
    pub recovery: u16,
    pub damage: i32,
    pub chip: i32,
    pub hitstun: u16,
    pub blockstun: u16,
    pub hitstop: u16,
    pub hitbox: Rect,
    pub guard: Guard,
    pub knockdown: bool,
    /// 0 = light, 1 = medium, 2 = heavy.
    pub strength: u8,
    pub kind: Kind,
    pub posture: Posture,
    /// Can be cancelled into specials/supers on contact.
    pub cancel: bool,
    pub hits: u8,
    pub hit_interval: u16,
    pub pushback: i32,
    /// Fully invulnerable for this many frames from the start of the move.
    pub invuln: u16,
    /// Velocity (forward, up) applied on the first active frame.
    pub launch: Option<(i32, i32)>,
    /// Forward speed applied every startup+active frame (on the ground).
    pub travel: i32,
    pub projectile: Option<ProjSpec>,
    pub meter: i32,
    /// Can hit an opponent who is in a juggle (AirHit) state.
    pub juggle: bool,
}

impl MoveData {
    pub fn total(&self) -> u16 {
        self.startup + self.active + self.recovery
    }
    pub fn is_active(&self, f: u16) -> bool {
        self.projectile.is_none() && f >= self.startup && f < self.startup + self.active
    }
}

const BASE: MoveData = MoveData {
    name: "",
    startup: 4,
    active: 3,
    recovery: 6,
    damage: 30,
    chip: 0,
    hitstun: 12,
    blockstun: 8,
    hitstop: 6,
    hitbox: Rect::new(100, 255, 330, 405),
    guard: Guard::Mid,
    knockdown: false,
    strength: 0,
    kind: Kind::Normal,
    posture: Posture::Stand,
    cancel: true,
    hits: 1,
    hit_interval: 0,
    pushback: 16,
    invuln: 0,
    launch: None,
    travel: 0,
    projectile: None,
    meter: 8,
    juggle: false,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoveId {
    // standing normals
    SLp,
    SMp,
    SHp,
    SLk,
    SMk,
    SHk,
    // crouching normals
    CLp,
    CMp,
    CHp,
    CLk,
    CMk,
    CHk,
    // jumping normals
    JLp,
    JMp,
    JHp,
    JLk,
    JMk,
    JHk,
    /// QCF + P
    Fireball(u8),
    /// F, D, DF + P
    Uppercut(u8),
    /// QCB + K
    SpinKick(u8),
    /// QCF x2 + P; the value is the super level (1..=3).
    Super(u8),
    /// B, DB, D + P/K while blocking (costs one level).
    AlphaCounter,
}

impl MoveId {
    pub const COUNT: usize = 23;

    /// Stable index for observations.
    pub fn index(self) -> usize {
        use MoveId::*;
        match self {
            SLp => 0,
            SMp => 1,
            SHp => 2,
            SLk => 3,
            SMk => 4,
            SHk => 5,
            CLp => 6,
            CMp => 7,
            CHp => 8,
            CLk => 9,
            CMk => 10,
            CHk => 11,
            JLp => 12,
            JMp => 13,
            JHp => 14,
            JLk => 15,
            JMk => 16,
            JHk => 17,
            Fireball(_) => 18,
            Uppercut(_) => 19,
            SpinKick(_) => 20,
            Super(_) => 21,
            AlphaCounter => 22,
        }
    }

    pub fn normal(posture: Posture, kick: bool, strength: u8) -> MoveId {
        use MoveId::*;
        const T: [[MoveId; 6]; 3] = [
            [SLp, SMp, SHp, SLk, SMk, SHk],
            [CLp, CMp, CHp, CLk, CMk, CHk],
            [JLp, JMp, JHp, JLk, JMk, JHk],
        ];
        let row = match posture {
            Posture::Stand => 0,
            Posture::Crouch => 1,
            Posture::Air => 2,
        };
        T[row][(kick as usize) * 3 + strength.min(2) as usize]
    }

    pub fn data(self) -> MoveData {
        use MoveId::*;
        let light = |d: MoveData| MoveData { strength: 0, hitstop: 6, pushback: 10, meter: 6, ..d };
        let med = |d: MoveData| MoveData { strength: 1, hitstop: 9, pushback: 12, meter: 9, ..d };
        let heavy = |d: MoveData| MoveData { strength: 2, hitstop: 12, pushback: 14, meter: 12, ..d };
        let crouch = MoveData { posture: Posture::Crouch, ..BASE };
        let air = MoveData {
            posture: Posture::Air,
            guard: Guard::Overhead,
            cancel: false,
            ..BASE
        };
        match self {
            SLp => light(MoveData { name: "Jab", ..BASE }),
            SMp => med(MoveData {
                name: "Strong",
                startup: 6,
                recovery: 10,
                damage: 60,
                hitstun: 16,
                blockstun: 12,
                hitbox: Rect::new(110, 265, 335, 405),
                ..BASE
            }),
            SHp => heavy(MoveData {
                name: "Fierce",
                startup: 8,
                active: 4,
                recovery: 18,
                damage: 100,
                hitstun: 20,
                blockstun: 15,
                hitbox: Rect::new(140, 295, 325, 400),
                ..BASE
            }),
            SLk => light(MoveData {
                name: "Short",
                startup: 5,
                recovery: 7,
                damage: 35,
                hitbox: Rect::new(90, 280, 70, 195),
                ..BASE
            }),
            SMk => med(MoveData {
                name: "Forward",
                startup: 7,
                recovery: 12,
                damage: 65,
                hitstun: 16,
                blockstun: 12,
                hitbox: Rect::new(80, 295, 175, 245),
                ..BASE
            }),
            SHk => heavy(MoveData {
                name: "Roundhouse",
                startup: 10,
                active: 4,
                recovery: 20,
                damage: 105,
                hitstun: 20,
                blockstun: 15,
                hitbox: Rect::new(60, 245, 285, 420),
                cancel: false,
                ..BASE
            }),
            CLp => light(MoveData {
                name: "Crouch Jab",
                active: 2,
                damage: 25,
                hitbox: Rect::new(150, 300, 195, 260),
                ..crouch
            }),
            CMp => med(MoveData {
                name: "Crouch Strong",
                startup: 6,
                recovery: 9,
                damage: 55,
                hitstun: 15,
                blockstun: 11,
                hitbox: Rect::new(140, 290, 200, 265),
                ..crouch
            }),
            CHp => heavy(MoveData {
                name: "Crouch Fierce",
                startup: 7,
                active: 5,
                recovery: 20,
                damage: 95,
                hitstun: 20,
                blockstun: 14,
                hitbox: Rect::new(0, 150, 300, 540),
                ..crouch
            }),
            CLk => light(MoveData {
                name: "Crouch Short",
                damage: 25,
                recovery: 7,
                hitbox: Rect::new(105, 285, 0, 120),
                guard: Guard::Low,
                ..crouch
            }),
            CMk => med(MoveData {
                name: "Crouch Forward",
                startup: 6,
                recovery: 11,
                damage: 55,
                hitstun: 15,
                blockstun: 11,
                hitbox: Rect::new(95, 305, 0, 90),
                guard: Guard::Low,
                ..crouch
            }),
            CHk => heavy(MoveData {
                name: "Sweep",
                startup: 8,
                active: 4,
                recovery: 24,
                damage: 90,
                blockstun: 14,
                hitbox: Rect::new(80, 290, 0, 90),
                guard: Guard::Low,
                knockdown: true,
                cancel: false,
                ..crouch
            }),
            JLp => light(MoveData {
                name: "Jump Jab",
                active: 8,
                recovery: 4,
                damage: 35,
                hitbox: Rect::new(100, 255, 150, 320),
                ..air
            }),
            JMp => med(MoveData {
                name: "Jump Strong",
                startup: 5,
                active: 6,
                recovery: 5,
                damage: 65,
                hitstun: 16,
                blockstun: 12,
                hitbox: Rect::new(100, 260, 130, 320),
                ..air
            }),
            JHp => heavy(MoveData {
                name: "Jump Fierce",
                startup: 7,
                active: 6,
                recovery: 6,
                damage: 100,
                hitstun: 20,
                blockstun: 15,
                hitbox: Rect::new(100, 265, 110, 320),
                ..air
            }),
            JLk => light(MoveData {
                name: "Jump Short",
                active: 10,
                recovery: 4,
                damage: 40,
                hitbox: Rect::new(90, 270, 10, 160),
                ..air
            }),
            JMk => med(MoveData {
                name: "Jump Forward",
                startup: 5,
                active: 7,
                recovery: 5,
                damage: 70,
                hitstun: 16,
                blockstun: 12,
                hitbox: Rect::new(90, 280, 0, 165),
                ..air
            }),
            JHk => heavy(MoveData {
                name: "Jump Roundhouse",
                startup: 7,
                active: 6,
                recovery: 6,
                damage: 100,
                hitstun: 20,
                blockstun: 15,
                hitbox: Rect::new(90, 290, 0, 170),
                ..air
            }),
            Fireball(s) => MoveData {
                name: "Fireball",
                startup: 12,
                active: 1,
                recovery: 32,
                damage: 80,
                chip: 10,
                hitstun: 22,
                blockstun: 18,
                hitstop: 10,
                kind: Kind::Special,
                cancel: false,
                strength: s,
                pushback: 18,
                meter: 15,
                projectile: Some(ProjSpec {
                    speed: [26, 33, 40][s.min(2) as usize],
                    half_w: 75,
                    y0: 250,
                    y1: 370,
                    hits: 1,
                    super_: false,
                }),
                ..BASE
            },
            Uppercut(s) => MoveData {
                name: "Rising Uppercut",
                startup: 3,
                active: 10,
                recovery: 20,
                damage: [100, 120, 140][s.min(2) as usize],
                chip: 8,
                hitstun: 30,
                blockstun: 20,
                hitstop: 12,
                hitbox: Rect::new(0, 170, 150, 620),
                knockdown: true,
                kind: Kind::Special,
                cancel: false,
                strength: s,
                pushback: 20,
                invuln: [0, 4, 8][s.min(2) as usize],
                launch: Some(([6, 8, 10][s.min(2) as usize], [38, 44, 50][s.min(2) as usize])),
                meter: 15,
                juggle: true,
                ..BASE
            },
            SpinKick(s) => MoveData {
                name: "Spin Kick",
                startup: 9,
                active: 27,
                recovery: 14,
                damage: 40,
                chip: 6,
                hitstun: 18,
                blockstun: 14,
                hitstop: 7,
                hitbox: Rect::new(-310, 310, 230, 310),
                kind: Kind::Special,
                cancel: false,
                strength: s,
                hits: 3,
                hit_interval: 9,
                pushback: 8,
                travel: [14, 18, 22][s.min(2) as usize],
                meter: 6,
                ..BASE
            },
            Super(level) => MoveData {
                name: "Super Fireball",
                startup: 8,
                active: 1,
                recovery: 30,
                damage: 55,
                chip: 12,
                hitstun: 24,
                blockstun: 14,
                hitstop: 4,
                kind: Kind::Super,
                cancel: false,
                strength: 2,
                pushback: 6,
                invuln: 9,
                meter: 0,
                juggle: true,
                projectile: Some(ProjSpec {
                    speed: 36,
                    half_w: 130,
                    y0: 180,
                    y1: 440,
                    hits: 1 + 2 * level.clamp(1, 3),
                    super_: true,
                }),
                ..BASE
            },
            AlphaCounter => MoveData {
                name: "Alpha Counter",
                startup: 4,
                active: 4,
                recovery: 22,
                damage: 60,
                hitstun: 20,
                blockstun: 16,
                hitstop: 12,
                hitbox: Rect::new(80, 300, 0, 420),
                knockdown: true,
                kind: Kind::Special,
                cancel: false,
                strength: 2,
                pushback: 30,
                invuln: 12,
                meter: 0,
                ..BASE
            },
        }
    }
}

/// Throw constants.
pub const THROW_RANGE: i32 = 240;
pub const THROW_DAMAGE: i32 = 120;
pub const THROW_FRAMES: u16 = 24;
pub const THROW_TECH_WINDOW: u16 = 7;
