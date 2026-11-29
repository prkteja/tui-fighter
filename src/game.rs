//! Deterministic match simulation. Integer-only, no RNG, no I/O:
//! the same inputs always produce the same states, and `Game` is `Clone`
//! so it can be snapshotted / restored (handy for RL and rollback).

use crate::fighter::*;
use crate::input::{self, Input, ALPHA, DP, QCB, QCF, QCF2};
use crate::moves::*;

pub const ARENA_W: i32 = 4800;
/// Max distance between fighters (they can't walk apart further; the
/// renderer's camera follows their midpoint, SF-style).
pub const MAX_SEP: i32 = 1900;
pub const WALL: i32 = HALF_W;
pub const FPS: u32 = 60;

#[derive(Clone, Debug)]
pub struct Config {
    pub max_health: i32,
    pub round_frames: u32,
    pub rounds_to_win: u8,
    /// "ROUND 1 ... FIGHT!" frames where input is ignored.
    pub intro_frames: u32,
    /// Frames between a KO / time-out and the next round.
    pub outro_frames: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config { max_health: 1000, round_frames: 99 * FPS, rounds_to_win: 2, intro_frames: 100, outro_frames: 180 }
    }
}

impl Config {
    /// No intro/outro dead time; useful for training.
    pub fn fast() -> Self {
        Config { intro_frames: 0, outro_frames: 1, ..Config::default() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Intro { f: u32 },
    Fight,
    RoundOver { f: u32, winner: Option<usize>, timeout: bool },
    MatchOver { winner: Option<usize> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    RoundStart { round: u8 },
    Hit { attacker: usize, damage: i32, combo: u32, counter: bool },
    Block { attacker: usize, chip: i32 },
    Throw { attacker: usize },
    ThrowTech,
    SuperStart { player: usize, level: u8 },
    AlphaCounter { player: usize },
    RoundEnd { winner: Option<usize>, timeout: bool },
    MatchEnd { winner: Option<usize> },
}

#[derive(Clone, Debug)]
pub struct Projectile {
    pub owner: usize,
    pub x: i32,
    pub y: i32,
    pub vx: i32,
    pub spec: ProjSpec,
    pub hits_left: u8,
    pub cooldown: u16,
    pub data: MoveData,
}

impl Projectile {
    pub fn rect(&self) -> Rect {
        Rect::new(self.x - self.spec.half_w, self.x + self.spec.half_w, self.y + self.spec.y0, self.y + self.spec.y1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectKind {
    Hit,
    Block,
    Counter,
}

/// Purely cosmetic (hit sparks); ignored by game logic.
#[derive(Clone, Copy, Debug)]
pub struct Effect {
    pub x: i32,
    pub y: i32,
    pub kind: EffectKind,
    pub ttl: u16,
}

/// A pending hit collected during detection, applied afterwards so that both
/// players are resolved simultaneously (trades are possible).
#[derive(Clone, Copy)]
struct HitInfo {
    attacker: usize,
    data: MoveData,
    src_x: i32,
    spark: (i32, i32),
    proj: Option<usize>,
    last_hit: bool,
}

#[derive(Clone, Debug)]
pub struct Game {
    pub cfg: Config,
    pub frame: u64,
    pub fighters: [Fighter; 2],
    pub projectiles: Vec<Projectile>,
    pub effects: Vec<Effect>,
    pub phase: Phase,
    pub timer: u32,
    pub round: u8,
    pub wins: [u8; 2],
    pub flash: u16,
    /// Events produced by the most recent `step`.
    pub events: Vec<Event>,
    /// Last combo shown per attacker: (hits, frames to display).
    pub combo_display: [(u32, u16); 2],
}

fn pair_mut(f: &mut [Fighter; 2], i: usize) -> (&mut Fighter, &mut Fighter) {
    let (a, b) = f.split_at_mut(1);
    if i == 0 { (&mut a[0], &mut b[0]) } else { (&mut b[0], &mut a[0]) }
}

impl Game {
    pub fn new(cfg: Config) -> Game {
        let h = cfg.max_health;
        let mut g = Game {
            fighters: [Fighter::new(0, 1, h), Fighter::new(0, -1, h)],
            projectiles: vec![],
            effects: vec![],
            phase: Phase::Fight,
            timer: cfg.round_frames,
            round: 0,
            wins: [0, 0],
            flash: 0,
            events: vec![],
            combo_display: [(0, 0); 2],
            frame: 0,
            cfg,
        };
        g.start_round();
        g
    }

    pub fn reset(&mut self) {
        *self = Game::new(self.cfg.clone());
    }

    pub fn done(&self) -> bool {
        matches!(self.phase, Phase::MatchOver { .. })
    }

    fn start_round(&mut self) {
        self.round += 1;
        let h = self.cfg.max_health;
        for (i, f) in self.fighters.iter_mut().enumerate() {
            let meter = f.meter;
            *f = Fighter::new(ARENA_W / 2 + if i == 0 { -350 } else { 350 }, if i == 0 { 1 } else { -1 }, h);
            f.meter = meter; // super meter carries over between rounds
        }
        self.projectiles.clear();
        self.effects.clear();
        self.timer = self.cfg.round_frames;
        self.flash = 0;
        self.combo_display = [(0, 0); 2];
        self.phase = if self.cfg.intro_frames > 0 { Phase::Intro { f: self.cfg.intro_frames } } else { Phase::Fight };
        self.events.push(Event::RoundStart { round: self.round });
    }

    /// Advance the simulation by one frame (1/60 s).
    pub fn step(&mut self, inputs: [Input; 2]) -> &[Event] {
        self.events.clear();
        self.frame += 1;

        let live = self.phase == Phase::Fight;
        for (i, inp) in inputs.iter().enumerate() {
            let inp = if live { *inp } else { Input::NONE };
            let facing = self.fighters[i].facing;
            self.fighters[i].buf.push(inp, facing);
        }

        match self.phase {
            Phase::Intro { f } => {
                self.phase = if f <= 1 { Phase::Fight } else { Phase::Intro { f: f - 1 } };
            }
            Phase::Fight => {
                if self.flash == 0 && self.timer > 0 {
                    self.timer -= 1;
                }
            }
            Phase::RoundOver { f, winner, timeout } => {
                if f <= 1 {
                    self.finish_round(winner);
                    return &self.events;
                }
                self.phase = Phase::RoundOver { f: f - 1, winner, timeout };
                for (i, fi) in self.fighters.iter_mut().enumerate() {
                    if Some(i) == winner && fi.neutral() && !fi.airborne() && f + 60 < self.cfg.outro_frames {
                        fi.set(Action::Win);
                    }
                }
            }
            Phase::MatchOver { .. } => return &self.events,
        }

        let prev_x = [self.fighters[0].x, self.fighters[1].x];
        for i in 0..2 {
            self.update_fighter(i, live);
        }
        self.resolve_push();
        self.enforce_separation(prev_x);
        self.update_facing();
        if self.flash > 0 {
            self.flash -= 1;
        } else {
            self.update_projectiles();
            self.detect_hits();
        }
        self.effects.retain_mut(|e| {
            e.ttl = e.ttl.saturating_sub(1);
            e.ttl > 0
        });
        for c in self.combo_display.iter_mut() {
            c.1 = c.1.saturating_sub(1);
        }
        if self.phase == Phase::Fight {
            self.check_round_end();
        }
        &self.events
    }

    fn finish_round(&mut self, winner: Option<usize>) {
        match winner {
            Some(w) => self.wins[w] += 1,
            None => {
                self.wins[0] += 1;
                self.wins[1] += 1;
            }
        }
        let need = self.cfg.rounds_to_win;
        if self.wins[0] >= need || self.wins[1] >= need {
            let w = match (self.wins[0] >= need, self.wins[1] >= need) {
                (true, false) => Some(0),
                (false, true) => Some(1),
                _ => None,
            };
            self.phase = Phase::MatchOver { winner: w };
            self.events.push(Event::MatchEnd { winner: w });
        } else {
            self.start_round();
        }
    }

    fn check_round_end(&mut self) {
        let dead = [self.fighters[0].health <= 0, self.fighters[1].health <= 0];
        let timeout = self.timer == 0;
        if !(dead[0] || dead[1] || timeout) {
            return;
        }
        let winner = if dead[0] || dead[1] {
            match dead {
                [true, false] => Some(1),
                [false, true] => Some(0),
                _ => None,
            }
        } else {
            let (a, b) = (self.fighters[0].health, self.fighters[1].health);
            if a > b { Some(0) } else if b > a { Some(1) } else { None }
        };
        for i in 0..2 {
            if dead[i] {
                let away = if self.fighters[i].x < self.fighters[1 - i].x { -1 } else { 1 };
                let f = &mut self.fighters[i];
                f.set(Action::Ko);
                f.freeze = 0;
                f.vy = f.vy.max(30);
                f.vx = away * 10;
                f.y = f.y.max(1);
            }
        }
        self.phase = Phase::RoundOver { f: self.cfg.outro_frames.max(1), winner, timeout: !dead[0] && !dead[1] };
        self.events.push(Event::RoundEnd { winner, timeout });
    }

    fn has_projectile(&self, owner: usize) -> bool {
        self.projectiles.iter().any(|p| p.owner == owner)
    }

    /// Is the opponent of `i` about to hit them? (drives proximity guard)
    fn threatened(&self, i: usize) -> bool {
        let me = &self.fighters[i];
        let opp = &self.fighters[1 - i];
        if let Some((mv, f)) = opp.current_move() {
            let d = mv.data();
            if f < d.startup + d.active && (opp.x - me.x).abs() < 600 {
                return true;
            }
        }
        self.projectiles.iter().any(|p| p.owner != i && (p.x - me.x).abs() < 1000 && (me.x - p.x).signum() == p.vx.signum())
    }

    // ------------------------------------------------------------------
    // Fighter decision making (reads input buffer)
    // ------------------------------------------------------------------

    fn update_fighter(&mut self, i: usize, live: bool) {
        if self.fighters[i].freeze > 0 {
            self.fighters[i].freeze -= 1;
            // Cancels can be input during hitstop and come out right after.
            // Likewise Alpha Counters and throw techs can be input during the freeze.
            let a = self.fighters[i].action;
            let cancel = self.fighters[i].contact && matches!(a, Action::Attack { .. });
            if live && (cancel || matches!(a, Action::Blockstun { .. } | Action::Thrown { .. })) {
                self.try_act(i);
            }
            return;
        }
        {
            let f = &mut self.fighters[i];
            f.invuln = f.invuln.saturating_sub(1);
            f.throw_invuln = f.throw_invuln.saturating_sub(1);
            f.action_age = f.action_age.saturating_add(1);
        }
        if live {
            self.try_act(i);
        }
        self.advance(i);
    }

    fn try_act(&mut self, i: usize) {
        let threatened = self.threatened(i);
        let own_proj = self.has_projectile(i);
        let opp_throwable = {
            let (me, opp) = (&self.fighters[i], &self.fighters[1 - i]);
            (opp.x - me.x).abs() <= THROW_RANGE
                && !opp.airborne()
                && opp.throw_invuln == 0
                && opp.invuln == 0
                && matches!(
                    opp.action,
                    Action::Stand | Action::Crouch | Action::WalkF | Action::WalkB | Action::Guard { .. } | Action::Attack { .. } | Action::Land { .. }
                )
                && opp.freeze == 0
        };
        let (me, opp) = pair_mut(&mut self.fighters, i);
        const PRESS_WIN: usize = 4;
        let pressed = me.buf.pressed(PRESS_WIN);
        let dir = me.buf.dir();

        // Throw tech.
        if let Action::Thrown { f } = me.action {
            if f < THROW_TECH_WINDOW && pressed & (input::HP | input::HK) != 0 {
                me.buf.consume(input::BUTTONS, PRESS_WIN);
                let away = if me.x < opp.x { -1 } else { 1 };
                me.set(Action::Land { f: 12 });
                opp.set(Action::Land { f: 12 });
                me.slide = away * 14;
                opp.slide = -away * 14;
                self.events.push(Event::ThrowTech);
            }
            return;
        }

        // Alpha Counter: from blockstun, B, DB, D + P/K, costs one level.
        if let Action::Blockstun { .. } = me.action {
            if !me.airborne() && me.meter >= 100 && pressed != 0 && me.buf.motion(&ALPHA, 16, 6).is_some() {
                me.buf.consume(input::BUTTONS, PRESS_WIN);
                me.meter -= 100;
                me.set(Action::Attack { mv: MoveId::AlphaCounter, f: 0 });
                me.invuln = MoveId::AlphaCounter.data().invuln;
                self.events.push(Event::AlphaCounter { player: i });
            }
            return;
        }

        let cur = me.current_move();
        let neutral = me.neutral();
        let in_air_free = matches!(me.action, Action::Jump) && !me.air_attacked;
        let cancel_ok = cur.map(|(mv, _)| me.contact && mv.data().cancel).unwrap_or(false);
        // Normals that are special-cancelable and all specials can be cancelled into a super.
        let super_cancel_ok = cur.map(|(mv, _)| me.contact && (mv.data().cancel || mv.data().kind == Kind::Special)).unwrap_or(false);
        let chain_from = cur.and_then(|(mv, _)| {
            let d = mv.data();
            (me.contact && d.kind == Kind::Normal && d.posture != Posture::Air).then_some(d.strength)
        });

        if pressed != 0 && (neutral || in_air_free || cancel_ok || super_cancel_ok || chain_from.is_some()) {
            let punches = pressed & input::PUNCHES;
            let kicks = pressed & input::KICKS;
            let pstr = strongest(punches, input::LP, input::MP, input::HP);
            let kstr = strongest(kicks, input::LK, input::MK, input::HK);
            let grounded = !me.airborne();
            let mut chosen: Option<MoveId> = None;

            if grounded && (neutral || super_cancel_ok) {
                if let Some(s) = pstr {
                    if me.meter >= 100 && me.buf.motion(&QCF2, 32, 8).is_some() {
                        let level = (s + 1).min((me.meter / 100) as u8);
                        chosen = Some(MoveId::Super(level));
                    }
                }
            }
            if chosen.is_none() && grounded && (neutral || cancel_ok) {
                if let Some(s) = pstr {
                    let dp = me.buf.motion(&DP, 15, 6);
                    let fb = if own_proj { None } else { me.buf.motion(&QCF, 15, 6) };
                    chosen = match (dp, fb) {
                        (Some(a), Some(b)) => Some(if a < b { MoveId::Uppercut(s) } else { MoveId::Fireball(s) }),
                        (Some(_), None) => Some(MoveId::Uppercut(s)),
                        (None, Some(_)) => Some(MoveId::Fireball(s)),
                        _ => None,
                    };
                }
                if chosen.is_none() {
                    if let Some(s) = kstr {
                        if me.buf.motion(&QCB, 15, 6).is_some() {
                            chosen = Some(MoveId::SpinKick(s));
                        }
                    }
                }
            }
            // Throw: forward/back + HP/HK in range.
            if chosen.is_none() && neutral && grounded && matches!(dir, 4 | 6) && pressed & (input::HP | input::HK) != 0 && opp_throwable {
                me.buf.consume(input::BUTTONS, PRESS_WIN);
                let back = dir == 4;
                me.set(Action::Throwing { f: 0, back });
                opp.set(Action::Thrown { f: 0 });
                opp.vx = 0;
                opp.vy = 0;
                opp.slide = 0;
                return;
            }
            if chosen.is_none() {
                let posture = if !grounded {
                    Posture::Air
                } else if matches!(dir, 1 | 2 | 3) {
                    Posture::Crouch
                } else {
                    Posture::Stand
                };
                // heaviest button wins; punches before kicks on ties
                let pick = match (pstr, kstr) {
                    (Some(p), Some(k)) if k > p => Some((true, k)),
                    (Some(p), _) => Some((false, p)),
                    (None, Some(k)) => Some((true, k)),
                    _ => None,
                };
                if let Some((kick, s)) = pick {
                    let ok = if !grounded {
                        in_air_free
                    } else if neutral {
                        true
                    } else {
                        chain_from.map(|from| s > from).unwrap_or(false)
                    };
                    if ok {
                        chosen = Some(MoveId::normal(posture, kick, s));
                    }
                }
            }
            if let Some(mv) = chosen {
                me.buf.consume(input::BUTTONS, PRESS_WIN);
                let d = mv.data();
                if let MoveId::Super(level) = mv {
                    me.meter -= level as i32 * 100;
                    me.freeze = 30;
                    opp.freeze = opp.freeze.max(30);
                    self.flash = 30;
                    self.events.push(Event::SuperStart { player: i, level });
                } else if d.kind == Kind::Special {
                    me.add_meter(d.meter);
                }
                if d.posture == Posture::Air {
                    me.air_attacked = true;
                } else {
                    me.vx = 0;
                }
                me.set(Action::Attack { mv, f: 0 });
                me.invuln = d.invuln;
                return;
            }
        }

        if neutral {
            let a = match dir {
                7 | 8 | 9 => Action::PreJump { f: 0, dir: [-1, 0, 1][(dir - 7) as usize] },
                1 => {
                    if threatened {
                        Action::Guard { crouch: true }
                    } else {
                        Action::Crouch
                    }
                }
                2 | 3 => Action::Crouch,
                4 => {
                    if threatened {
                        Action::Guard { crouch: false }
                    } else {
                        Action::WalkB
                    }
                }
                6 => Action::WalkF,
                _ => Action::Stand,
            };
            me.set(a);
        }
    }

    // ------------------------------------------------------------------
    // Physics / state progression
    // ------------------------------------------------------------------

    fn advance(&mut self, i: usize) {
        let mut spawn: Option<Projectile> = None;
        let mut throw_release: Option<bool> = None;
        {
            let f = &mut self.fighters[i];
            match f.action {
                Action::Stand | Action::Crouch | Action::Guard { .. } | Action::Win => {}
                Action::WalkF => f.x += f.facing * WALK_F,
                Action::WalkB => f.x -= f.facing * WALK_B,
                Action::PreJump { f: n, dir } => {
                    if n + 1 >= PREJUMP {
                        f.set(Action::Jump);
                        f.air_attacked = false;
                        f.vy = JUMP_VY;
                        f.vx = dir * f.facing * JUMP_VX;
                    } else {
                        f.action = Action::PreJump { f: n + 1, dir };
                    }
                }
                Action::Jump | Action::AirHit { .. } | Action::Falling { .. } | Action::Ko => {}
                Action::Land { f: n } => {
                    if n <= 1 {
                        f.set(Action::Stand);
                    } else {
                        f.action = Action::Land { f: n - 1 };
                    }
                }
                Action::Attack { mv, f: n } => {
                    let d = mv.data();
                    if n == d.startup {
                        if let Some((fx, fy)) = d.launch {
                            f.vx = fx * f.facing;
                            f.vy = fy;
                        }
                        if let Some(spec) = d.projectile {
                            spawn = Some(Projectile {
                                owner: i,
                                x: f.x + f.facing * 250,
                                y: f.y,
                                vx: spec.speed * f.facing,
                                spec,
                                hits_left: spec.hits,
                                cooldown: 0,
                                data: d,
                            });
                        }
                    }
                    if d.travel != 0 && n < d.startup + d.active {
                        f.x += d.travel * f.facing;
                    }
                    if n + 1 >= d.total() {
                        if f.airborne() {
                            if d.posture == Posture::Air {
                                f.set(Action::Jump);
                            } else {
                                f.set(Action::Falling { rec: 12 });
                            }
                        } else {
                            f.set(if d.posture == Posture::Crouch { Action::Crouch } else { Action::Stand });
                        }
                    } else {
                        f.action = Action::Attack { mv, f: n + 1 };
                    }
                }
                Action::Hitstun { f: n, crouch } => {
                    if n <= 1 {
                        f.set(if crouch { Action::Crouch } else { Action::Stand });
                    } else {
                        f.action = Action::Hitstun { f: n - 1, crouch };
                    }
                }
                Action::Blockstun { f: n, crouch } => {
                    if n <= 1 {
                        if f.airborne() {
                            f.set(Action::Jump);
                            f.air_attacked = true;
                        } else {
                            f.set(if crouch { Action::Crouch } else { Action::Stand });
                        }
                    } else {
                        f.action = Action::Blockstun { f: n - 1, crouch };
                    }
                }
                Action::Knockdown { f: n } => {
                    if n <= 1 {
                        f.set(Action::Stand);
                        f.throw_invuln = 10;
                    } else {
                        f.action = Action::Knockdown { f: n - 1 };
                    }
                }
                Action::Throwing { f: n, back } => {
                    if n == 10 {
                        throw_release = Some(back);
                    }
                    if n + 1 >= THROW_FRAMES {
                        f.set(Action::Stand);
                    } else {
                        f.action = Action::Throwing { f: n + 1, back };
                    }
                }
                Action::Thrown { f: n } => f.action = Action::Thrown { f: n + 1 },
            }

            // Airborne physics.
            if f.airborne() && !matches!(f.action, Action::Thrown { .. }) {
                f.x += f.vx;
                f.y += f.vy;
                f.vy -= GRAVITY;
                if f.y <= 0 {
                    f.y = 0;
                    f.vy = 0;
                    f.vx = 0;
                    land(f);
                }
            }
            if f.slide != 0 {
                f.x += f.slide;
                f.slide -= f.slide.signum();
            }
            f.x = f.x.clamp(WALL, ARENA_W - WALL);
        }
        if let Some(p) = spawn {
            self.projectiles.push(p);
        }
        if let Some(back) = throw_release {
            self.release_throw(i, back);
        }
    }

    fn release_throw(&mut self, i: usize, back: bool) {
        let (me, opp) = pair_mut(&mut self.fighters, i);
        if !matches!(opp.action, Action::Thrown { .. }) {
            return;
        }
        let dir = if back { -me.facing } else { me.facing };
        opp.x = (me.x + dir * 150).clamp(WALL, ARENA_W - WALL);
        opp.health -= THROW_DAMAGE;
        opp.set(Action::AirHit { kd: true });
        opp.y = 1;
        opp.vy = 26;
        opp.vx = dir * 16;
        opp.combo = 1;
        me.add_meter(15);
        self.events.push(Event::Throw { attacker: i });
        self.effects.push(Effect { x: opp.x, y: 300, kind: EffectKind::Hit, ttl: 10 });
    }

    fn resolve_push(&mut self) {
        let (a, b) = (&self.fighters[0], &self.fighters[1]);
        let (Some(pa), Some(pb)) = (a.pushbox(), b.pushbox()) else { return };
        if !pa.intersects(&pb) {
            return;
        }
        let overlap = (PUSH_HALF_W * 2) - (a.x - b.x).abs();
        if overlap <= 0 {
            return;
        }
        // Direction player 0 gets pushed.
        let dir0 = if a.x < b.x {
            -1
        } else if a.x > b.x {
            1
        } else {
            -a.facing
        };
        let half = (overlap + 1) / 2;
        self.fighters[0].x += dir0 * half;
        self.fighters[1].x -= dir0 * half;
        // If someone got pinned against a wall, push the other one further.
        for i in 0..2 {
            let x = self.fighters[i].x;
            let clamped = x.clamp(WALL, ARENA_W - WALL);
            if clamped != x {
                let diff = clamped - x;
                self.fighters[i].x = clamped;
                self.fighters[1 - i].x += diff;
            }
        }
        for f in self.fighters.iter_mut() {
            f.x = f.x.clamp(WALL, ARENA_W - WALL);
        }
    }

    /// Keep both fighters within one screen: whoever moved away gets held back.
    fn enforce_separation(&mut self, prev_x: [i32; 2]) {
        let (x0, x1) = (self.fighters[0].x, self.fighters[1].x);
        let mut excess = (x1 - x0).abs() - MAX_SEP;
        if excess <= 0 {
            return;
        }
        let left = if x0 <= x1 { 0 } else { 1 };
        // outward movement this frame for each fighter (positive = moved away)
        let out = |i: usize| {
            let d = self.fighters[i].x - prev_x[i];
            if i == left { -d } else { d }
        };
        let moved = [out(0).max(0), out(1).max(0)];
        for i in 0..2 {
            let take = moved[i].min(excess);
            let dir = if i == left { 1 } else { -1 };
            self.fighters[i].x += dir * take;
            excess -= take;
        }
        if excess > 0 {
            // e.g. both knocked apart: split the rest
            let l = left;
            self.fighters[l].x += excess / 2;
            self.fighters[1 - l].x -= excess - excess / 2;
        }
        for f in self.fighters.iter_mut() {
            f.x = f.x.clamp(WALL, ARENA_W - WALL);
        }
    }

    fn update_facing(&mut self) {
        for i in 0..2 {
            let ox = self.fighters[1 - i].x;
            let f = &mut self.fighters[i];
            let can_turn = f.neutral() || matches!(f.action, Action::Land { .. } | Action::Knockdown { .. } | Action::PreJump { f: 0, .. });
            if can_turn && ox != f.x && !f.airborne() {
                let want = (ox - f.x).signum();
                if want != f.facing {
                    f.facing = want;
                    // turning around flips the meaning of walk directions
                    match f.action {
                        Action::WalkF => f.set(Action::WalkB),
                        Action::WalkB => f.set(Action::WalkF),
                        _ => {}
                    }
                }
            }
        }
    }

    fn update_projectiles(&mut self) {
        for p in self.projectiles.iter_mut() {
            // Multi-hit projectiles hold position while grinding through hits.
            if p.cooldown == 0 || p.spec.hits == 1 {
                p.x += p.vx;
            }
            p.cooldown = p.cooldown.saturating_sub(1);
        }
        // Projectile vs projectile: they cancel hit-for-hit.
        let n = self.projectiles.len();
        for a in 0..n {
            for b in (a + 1)..n {
                let (pa, pb) = (&self.projectiles[a], &self.projectiles[b]);
                if pa.owner != pb.owner && pa.hits_left > 0 && pb.hits_left > 0 && pa.rect().intersects(&pb.rect()) {
                    let m = pa.hits_left.min(pb.hits_left);
                    let (x, y) = ((pa.x + pb.x) / 2, pa.y + (pa.spec.y0 + pa.spec.y1) / 2);
                    self.projectiles[a].hits_left -= m;
                    self.projectiles[b].hits_left -= m;
                    self.effects.push(Effect { x, y, kind: EffectKind::Block, ttl: 8 });
                }
            }
        }
        self.projectiles.retain(|p| p.hits_left > 0 && p.x > -400 && p.x < ARENA_W + 400);
    }

    // ------------------------------------------------------------------
    // Hit detection & resolution
    // ------------------------------------------------------------------

    fn detect_hits(&mut self) {
        let mut hits: Vec<HitInfo> = Vec::new();
        for i in 0..2 {
            let att = &self.fighters[i];
            let def = &self.fighters[1 - i];
            if let (Some(hb), Some((mv, _))) = (att.hitbox(), att.current_move()) {
                let d = mv.data();
                if def.in_hitstun() && matches!(def.action, Action::AirHit { .. }) && !d.juggle {
                    continue;
                }
                if let Some(hurt) = def.hurtboxes().iter().find(|h| h.intersects(&hb)) {
                    let sx = (hb.x0.max(hurt.x0) + hb.x1.min(hurt.x1)) / 2;
                    let sy = (hb.y0.max(hurt.y0) + hb.y1.min(hurt.y1)) / 2;
                    hits.push(HitInfo { attacker: i, data: d, src_x: att.x, spark: (sx, sy), proj: None, last_hit: att.hits_done + 1 >= d.hits });
                }
            }
        }
        for (pi, p) in self.projectiles.iter().enumerate() {
            if p.cooldown > 0 || p.hits_left == 0 {
                continue;
            }
            let def = &self.fighters[1 - p.owner];
            if matches!(def.action, Action::AirHit { .. }) && !p.data.juggle {
                continue;
            }
            let r = p.rect();
            if def.hurtboxes().iter().any(|h| h.intersects(&r)) {
                hits.push(HitInfo {
                    attacker: p.owner,
                    data: p.data,
                    // Block direction follows the projectile's travel, not its
                    // position (it may spawn overlapping / behind the defender).
                    src_x: def.x - p.vx.signum(),
                    spark: (p.x, p.y + (p.spec.y0 + p.spec.y1) / 2),
                    proj: Some(pi),
                    last_hit: p.hits_left <= 1,
                });
            }
        }
        // a fighter can only be hit once per frame; first collected wins
        let mut taken = [false; 2];
        for h in hits {
            let def = 1 - h.attacker;
            if taken[def] {
                continue;
            }
            taken[def] = true;
            self.apply_hit(h);
        }
        self.projectiles.retain(|p| p.hits_left > 0);
    }

    fn apply_hit(&mut self, h: HitInfo) {
        let i = h.attacker;
        let d = h.data;
        let (att, def) = pair_mut(&mut self.fighters, i);

        // Mark contact on the source.
        match h.proj {
            Some(pi) => {
                let p = &mut self.projectiles[pi];
                p.hits_left -= 1;
                p.cooldown = 6;
            }
            None => {
                att.contact = true;
                att.hits_done += 1;
                if let Action::Attack { f, .. } = att.action {
                    att.next_hit_f = f + d.hit_interval.max(1);
                }
            }
        }

        // Blocking is decided by holding *away from the attack*, not by facing,
        // so cross-ups must be blocked the other way.
        let held = def.buf.held;
        let away_bit = if h.src_x > def.x {
            input::LEFT
        } else if h.src_x < def.x {
            input::RIGHT
        } else if def.facing > 0 {
            input::LEFT
        } else {
            input::RIGHT
        };
        let toward_bit = if away_bit == input::LEFT { input::RIGHT } else { input::LEFT };
        let holding_back = held.has(away_bit) && !held.has(toward_bit);
        let crouching = held.has(input::DOWN) && !held.has(input::UP);
        let airborne = def.airborne();
        let can_block_state = matches!(
            def.action,
            Action::Stand | Action::Crouch | Action::WalkB | Action::Guard { .. } | Action::Blockstun { .. } | Action::Jump
        );
        let guard_ok = if airborne {
            // Alpha-style air guard: works against everything but ground normals.
            d.kind != Kind::Normal || d.posture == Posture::Air
        } else {
            match d.guard {
                Guard::Mid => true,
                Guard::Low => crouching,
                Guard::Overhead => !crouching,
            }
        };
        let blocked = holding_back && can_block_state && guard_ok;
        let push_dir = if def.x >= att.x { 1 } else { -1 };
        let push_dir = if def.x == att.x { -def.facing } else { push_dir };
        let at_wall = (push_dir > 0 && def.x >= ARENA_W - WALL - 20) || (push_dir < 0 && def.x <= WALL + 20);

        let stop = d.hitstop;
        if blocked {
            def.health -= d.chip;
            def.set(Action::Blockstun { f: d.blockstun, crouch: crouching && !airborne });
            def.freeze = stop;
            if h.proj.is_none() {
                att.freeze = stop;
            }
            if at_wall && h.proj.is_none() && !att.airborne() {
                att.slide = -push_dir * d.pushback;
            } else {
                def.slide = push_dir * d.pushback;
            }
            att.add_meter(d.meter / 2);
            def.add_meter(2);
            self.events.push(Event::Block { attacker: i, chip: d.chip });
            self.effects.push(Effect { x: h.spark.0, y: h.spark.1, kind: EffectKind::Block, ttl: 8 });
            return;
        }

        let counter = matches!(def.action, Action::Attack { mv, f } if f < mv.data().startup);
        def.combo = if def.in_hitstun() { def.combo + 1 } else { 1 };
        if def.combo == 1 {
            def.combo_damage = 0;
        }
        let scale = match def.combo {
            0..=2 => 100,
            n => (100 - 10 * (n as i32 - 2)).max(40),
        };
        let mut dmg = d.damage * scale / 100;
        if counter {
            dmg = dmg * 5 / 4;
        }
        let dmg = dmg.max(1);
        def.health = (def.health - dmg).max(0);
        def.combo_damage += dmg;

        let launch = airborne || (d.knockdown && (h.proj.is_none() || h.last_hit)) || (d.kind == Kind::Super && h.last_hit);
        if launch {
            let kd = d.knockdown || d.kind != Kind::Normal || d.strength >= 2 || def.health <= 0;
            def.set(Action::AirHit { kd });
            def.y = def.y.max(1);
            def.vy = if airborne { 20 } else { 28 };
            def.vx = push_dir * 10;
        } else {
            def.set(Action::Hitstun { f: d.hitstun, crouch: def.crouching() || crouching });
        }
        def.freeze = stop;
        if h.proj.is_none() {
            att.freeze = stop;
        }
        if at_wall && h.proj.is_none() && !att.airborne() {
            att.slide = -push_dir * d.pushback;
        } else if !launch {
            def.slide = push_dir * d.pushback;
        }
        att.add_meter(d.meter);
        def.add_meter(d.meter / 3);
        let combo = def.combo;
        self.combo_display[i] = (combo, if combo >= 2 { 90 } else { 0 });
        self.events.push(Event::Hit { attacker: i, damage: dmg, combo, counter });
        let kind = if counter { EffectKind::Counter } else { EffectKind::Hit };
        self.effects.push(Effect { x: h.spark.0, y: h.spark.1, kind, ttl: 10 });
    }
}

fn strongest(bits: u16, l: u16, m: u16, h: u16) -> Option<u8> {
    if bits & h != 0 {
        Some(2)
    } else if bits & m != 0 {
        Some(1)
    } else if bits & l != 0 {
        Some(0)
    } else {
        None
    }
}

fn land(f: &mut Fighter) {
    match f.action {
        Action::Jump => f.set(Action::Land { f: 3 }),
        Action::Attack { mv, .. } => {
            let d = mv.data();
            f.set(Action::Land { f: if d.posture == Posture::Air { 4 } else { 14 } });
        }
        Action::Falling { rec } => f.set(Action::Land { f: rec }),
        Action::Blockstun { .. } => f.set(Action::Land { f: 3 }),
        Action::AirHit { kd: true } => {
            f.set(Action::Knockdown { f: KNOCKDOWN });
            f.combo = 0;
        }
        Action::AirHit { kd: false } => {
            f.set(Action::Land { f: 6 });
            f.combo = 0;
        }
        Action::Ko => {}
        _ => f.set(Action::Land { f: 3 }),
    }
}
