//! Half-block sprite renderer with a following camera and a diffing cell buffer.
//!
//! Scale: 1 column = 1 sprite pixel = 25/3 world units, 1 row = 2 pixels.
//! A standing fighter (500 units tall) is 30 rows.

use std::io::{self, Write};

use crossterm::{
    cursor::MoveTo,
    queue,
    style::{Attribute, Color, Print, SetAttribute, SetBackgroundColor, SetForegroundColor},
    terminal::{Clear, ClearType},
};

use sf::fighter::{Action, Fighter, MAX_METER};
use sf::game::{ARENA_W, EffectKind, Game, MAX_SEP, Phase};
use sf::moves::{MoveId, Rect};

use super::sprites::{self, class};

/// world units -> columns / rows
pub const fn ucol(u: i32) -> i32 {
    (u * 3).div_euclid(25)
}
pub const fn urow(u: i32) -> i32 {
    (u * 3).div_euclid(50)
}

const HUD_ROWS: i32 = 10;
const BOTTOM_ROWS: i32 = 4;
const ARENA_ROWS: i32 = 66;
/// Smallest terminal that shows everything.
pub const MIN_H: u16 = (HUD_ROWS + ARENA_ROWS + BOTTOM_ROWS) as u16;
pub const MIN_W: u16 = (ucol(MAX_SEP) + 2 * 44) as u16;
pub const WANT_H: u16 = 100;

#[derive(Clone, Copy, PartialEq)]
struct Cell {
    ch: char,
    fg: Color,
    bg: Color,
    bold: bool,
}

const BLANK: Cell = Cell { ch: ' ', fg: Color::Reset, bg: Color::Reset, bold: false };

struct Palette {
    skin: (u8, u8, u8),
    vest: (u8, u8, u8),
    pants: (u8, u8, u8),
    hair: (u8, u8, u8),
    accent: (u8, u8, u8),
    glow: (u8, u8, u8),
    core: (u8, u8, u8),
    ui: Color,
}

const PALETTES: [Palette; 2] = [
    Palette {
        skin: (234, 192, 152),
        vest: (70, 140, 235),
        pants: (40, 78, 165),
        hair: (120, 120, 140),
        accent: (236, 236, 236),
        glow: (90, 170, 255),
        core: (225, 245, 255),
        ui: Color::Rgb { r: 90, g: 170, b: 255 },
    },
    Palette {
        skin: (214, 164, 124),
        vest: (225, 62, 50),
        pants: (135, 32, 32),
        hair: (215, 180, 70),
        accent: (245, 205, 70),
        glow: (255, 140, 40),
        core: (255, 240, 200),
        ui: Color::Rgb { r: 255, g: 90, b: 70 },
    },
];

fn rgb(c: (u8, u8, u8)) -> Color {
    Color::Rgb { r: c.0, g: c.1, b: c.2 }
}

#[derive(Clone, Copy)]
enum Tint {
    Normal,
    Flash,
    Dim,
    Gold,
}

pub struct Renderer {
    w: u16,
    h: u16,
    cells: Vec<Cell>,
    prev: Vec<Cell>,
    full_redraw: bool,
    shown_health: [i32; 2],
    pub hitboxes: bool,
}

/// Screen-space mapping for one frame.
#[derive(Clone, Copy)]
struct View {
    left_units: i32,
    feet_row: i32,
}

impl View {
    fn col(&self, x: i32) -> i32 {
        ucol(x - self.left_units)
    }
    fn row(&self, y: i32) -> i32 {
        self.feet_row - urow(y)
    }
}

impl Renderer {
    pub fn new() -> Renderer {
        Renderer { w: 0, h: 0, cells: vec![], prev: vec![], full_redraw: true, shown_health: [i32::MAX; 2], hitboxes: false }
    }

    fn resize(&mut self, w: u16, h: u16) {
        if (w, h) != (self.w, self.h) {
            self.w = w;
            self.h = h;
            self.cells = vec![BLANK; w as usize * h as usize];
            self.prev = vec![BLANK; w as usize * h as usize];
            self.full_redraw = true;
        }
    }

    fn cell(&mut self, x: i32, y: i32) -> Option<&mut Cell> {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return None;
        }
        let w = self.w as usize;
        Some(&mut self.cells[y as usize * w + x as usize])
    }

    fn put(&mut self, x: i32, y: i32, ch: char, fg: Color, bold: bool) {
        if let Some(c) = self.cell(x, y) {
            c.ch = ch;
            c.fg = fg;
            c.bold = bold;
        }
    }

    fn bg(&mut self, x: i32, y: i32, bg: Color) {
        if let Some(c) = self.cell(x, y) {
            c.bg = bg;
        }
    }

    fn text(&mut self, x: i32, y: i32, s: &str, fg: Color, bold: bool) {
        for (i, ch) in s.chars().enumerate() {
            self.put(x + i as i32, y, ch, fg, bold);
        }
    }

    fn text_center(&mut self, cx: i32, y: i32, s: &str, fg: Color, bold: bool) {
        let n = s.chars().count() as i32;
        self.text(cx - n / 2, y, s, fg, bold);
    }

    /// Generic text screen (used for the "please resize" prompt).
    pub fn draw_message(&mut self, out: &mut impl Write, size: (u16, u16), lines: &[String]) -> io::Result<()> {
        self.resize(size.0, size.1);
        self.cells.fill(BLANK);
        let cy = self.h as i32 / 2 - lines.len() as i32 / 2;
        for (i, l) in lines.iter().enumerate() {
            let color = if i == 0 { Color::Yellow } else { Color::White };
            self.text_center(self.w as i32 / 2, cy + i as i32, l, color, i == 0);
        }
        self.flush(out)
    }

    pub fn draw(&mut self, out: &mut impl Write, g: &Game, size: (u16, u16), status: &str) -> io::Result<()> {
        self.resize(size.0, size.1);
        self.cells.fill(BLANK);
        let (w, h) = (self.w as i32, self.h as i32);

        // Camera: follow the fighters' midpoint, clamped to the stage.
        let view_units = w * 25 / 3;
        let mid = (g.fighters[0].x + g.fighters[1].x) / 2;
        let center = if view_units >= ARENA_W { ARENA_W / 2 } else { mid.clamp(view_units / 2, ARENA_W - view_units / 2) };
        let floor_row = h - BOTTOM_ROWS;
        let v = View { left_units: center - view_units / 2, feet_row: floor_row - 1 };

        // floor (only where the stage exists) + drop shadows
        let (c0, c1) = (v.col(0).max(0), v.col(ARENA_W).min(w - 1));
        for c in c0..=c1 {
            self.put(c, floor_row, '▀', Color::Rgb { r: 70, g: 70, b: 80 }, false);
        }
        for f in &g.fighters {
            let cx = v.col(f.x);
            let half = (14 - urow(f.y) / 4).max(5);
            for dx in -half..=half {
                self.put(cx + dx, floor_row, '▀', Color::Rgb { r: 30, g: 30, b: 36 }, false);
            }
        }

        if self.hitboxes {
            for f in &g.fighters {
                for hb in f.hurtboxes() {
                    self.rect_bg(&hb, v, Color::Rgb { r: 20, g: 30, b: 90 });
                }
            }
            for p in &g.projectiles {
                self.rect_bg(&p.rect(), v, Color::Rgb { r: 80, g: 20, b: 80 });
            }
            for f in &g.fighters {
                if let Some(hb) = f.hitbox() {
                    self.rect_bg(&hb, v, Color::Rgb { r: 120, g: 20, b: 20 });
                }
            }
        }

        // Draw the defender first so attacks render on top.
        let order = if g.fighters[0].current_move().is_some() { [1, 0] } else { [0, 1] };
        for &i in &order {
            self.draw_fighter(&g.fighters[i], i, g, v);
        }

        for p in &g.projectiles {
            let name = match (p.spec.super_, (g.frame / 4) % 2) {
                (false, 0) => "fireball0",
                (false, _) => "fireball1",
                (true, 0) => "super0",
                (true, _) => "super1",
            };
            let pal = &PALETTES[p.owner];
            let (glow, core) = if p.spec.super_ { ((255, 215, 60), (255, 250, 220)) } else { (pal.glow, pal.core) };
            let y = p.y + (p.spec.y0 + p.spec.y1) / 2;
            self.blit(sprites::get(name), v.col(p.x), v.row(y), p.vx.signum(), |cl| if cl == class::CORE { core } else { glow }, false);
        }

        for e in &g.effects {
            let (name, color) = match e.kind {
                EffectKind::Hit => (if e.ttl > 5 { "spark_big" } else { "spark_small" }, (255, 250, 210)),
                EffectKind::Counter => (if e.ttl > 5 { "spark_big" } else { "spark_small" }, (255, 210, 40)),
                EffectKind::Block => ("spark_block", (130, 180, 255)),
            };
            self.blit(sprites::get(name), v.col(e.x), v.row(e.y), 1, |_| color, true);
        }

        self.draw_hud(g);
        self.draw_banner(g, HUD_ROWS + 8);
        self.draw_meters(g, floor_row + 1);

        let help = "P1  WASD move  R T Y punch  F G H kick      P2  Arrows move  U I O punch  J K L kick      Esc quit  P pause  F1 hitboxes  F2 CPU";
        self.text_center(w / 2, floor_row + 2, help, Color::DarkGrey, false);
        if !status.is_empty() {
            self.text_center(w / 2, floor_row + 3, status, Color::DarkYellow, false);
        }
        self.flush(out)
    }

    fn blit(&mut self, s: &sprites::Sprite, cx: i32, row: i32, facing: i32, color: impl Fn(u8) -> (u8, u8, u8), bold: bool) {
        for &(dx, dy, ch, cl) in &s.cells {
            let col = if facing >= 0 { cx + dx } else { cx - dx };
            self.put(col, row + dy, ch, rgb(color(cl)), bold);
        }
    }

    fn rect_bg(&mut self, r: &Rect, v: View, color: Color) {
        let (c0, c1) = (v.col(r.x0), v.col(r.x1 - 1));
        let (r0, r1) = (v.row(r.y1 - 1), v.row(r.y0));
        for row in r0..=r1 {
            for c in c0..=c1 {
                self.bg(c, row, color);
            }
        }
    }

    fn draw_fighter(&mut self, f: &Fighter, idx: usize, g: &Game, v: View) {
        let pal = &PALETTES[idx];
        let mut tint = Tint::Normal;
        if f.freeze > 0 && matches!(f.action, Action::Hitstun { .. } | Action::AirHit { .. }) {
            tint = Tint::Flash;
        }
        if matches!(f.action, Action::Attack { mv: MoveId::Super(_) | MoveId::AlphaCounter, .. }) && (g.frame / 3) % 2 == 0 {
            tint = Tint::Gold;
        }
        if f.invuln > 0 && (g.frame / 3) % 2 == 0 && !matches!(f.action, Action::Knockdown { .. }) {
            tint = Tint::Dim;
        }
        let base = |cl: u8| match cl {
            class::SKIN => pal.skin,
            class::VEST => pal.vest,
            class::PANTS => pal.pants,
            class::HAIR => pal.hair,
            class::ACCENT => pal.accent,
            class::DETAIL => (30, 30, 30),
            _ => pal.vest,
        };
        let color = |cl: u8| {
            let c = base(cl);
            match tint {
                Tint::Normal => c,
                Tint::Flash => (255, 255, 255),
                Tint::Dim => (c.0 / 2, c.1 / 2, c.2 / 2),
                Tint::Gold => (c.0.saturating_add(90), c.1.saturating_add(70), c.2 / 2),
            }
        };
        let sprite = sprites::get(pose(f, g.frame));
        self.blit(sprite, v.col(f.x), v.row(f.y), f.facing, color, false);
    }

    fn draw_hud(&mut self, g: &Game) {
        let w = self.w as i32;
        let max = g.cfg.max_health;
        let bar = (w / 2 - 16).max(10);
        for i in 0..2 {
            let f = &g.fighters[i];
            // lagging red "recent damage" segment
            let sh = &mut self.shown_health[i];
            if *sh == i32::MAX || f.health > *sh {
                *sh = f.health;
            } else if *sh > f.health && f.combo == 0 {
                *sh = (*sh - 6).max(f.health);
            }
            let shown = *sh;
            let fill = (f.health * bar + max - 1) / max;
            let lag = (shown * bar + max - 1) / max;
            for k in 0..bar {
                let col = if i == 0 { 2 + k } else { w - 3 - k };
                let color = if k < fill {
                    if f.health * 4 < max { Color::Rgb { r: 255, g: 70, b: 50 } } else { Color::Rgb { r: 250, g: 215, b: 60 } }
                } else if k < lag {
                    Color::Rgb { r: 150, g: 20, b: 20 }
                } else {
                    Color::Rgb { r: 45, g: 45, b: 50 }
                };
                self.put(col, 1, '█', color, false);
                self.put(col, 2, '▀', color, false);
            }
            let name = format!("P{}", i + 1);
            let stars: String = (0..g.cfg.rounds_to_win).map(|k| if k < g.wins[i] { '★' } else { '☆' }).collect();
            let ui = PALETTES[i].ui;
            if i == 0 {
                self.text(2, 0, &name, ui, true);
                self.text(6, 0, &stars, Color::Yellow, false);
            } else {
                self.text(w - 4, 0, &name, ui, true);
                self.text(w - 5 - stars.chars().count() as i32, 0, &stars, Color::Yellow, false);
            }
            let (hits, ttl) = g.combo_display[i];
            if ttl > 0 && hits >= 2 {
                let s = format!("{hits} HITS");
                let tw = big_width(&s);
                let x = if i == 0 { 2 } else { w - 2 - tw };
                self.big_text(x, 4, &s, Color::Rgb { r: 255, g: 200, b: 40 });
            }
        }
        let secs = (g.timer + 59) / 60;
        let t = format!("{secs:02}");
        self.big_text(w / 2 - big_width(&t) / 2, 0, &t, Color::White);
        self.text_center(w / 2, 8, &format!("ROUND {}", g.round), Color::DarkGrey, false);
    }

    fn draw_meters(&mut self, g: &Game, row: i32) {
        let seg = ((self.w as i32 / 2 - 30) / 3).clamp(6, 24);
        let w = self.w as i32;
        for i in 0..2 {
            let m = g.fighters[i].meter;
            let level = m / 100;
            let part = (m % 100) * seg / 100;
            let mut s = String::new();
            for l in 0..3 {
                for k in 0..seg {
                    s.push(if l < level || (l == level && k < part) { '▰' } else { '▱' });
                }
                if l < 2 {
                    s.push(' ');
                }
            }
            let label = if m >= MAX_METER { "MAX".to_string() } else { format!("Lv{level}") };
            let color = if level > 0 { Color::Yellow } else { Color::DarkYellow };
            if i == 0 {
                self.text(2, row, &label, color, true);
                self.text(6, row, &s, color, false);
            } else {
                let n = s.chars().count() as i32;
                self.text(w - 6 - n, row, &s, color, false);
                self.text(w - 5, row, &label, color, true);
            }
        }
    }

    fn draw_banner(&mut self, g: &Game, row: i32) {
        let red = Color::Rgb { r: 255, g: 60, b: 40 };
        let text: Option<(String, Color)> = match g.phase {
            Phase::Intro { f } => Some(if f > 40 { (format!("ROUND {}", g.round), Color::White) } else { ("FIGHT!".into(), red) }),
            Phase::RoundOver { f, winner, timeout } => {
                let elapsed = g.cfg.outro_frames.saturating_sub(f);
                if elapsed < 70 {
                    Some((if timeout { "TIME OVER".into() } else { "K.O.".into() }, red))
                } else {
                    Some((winner.map(|w| format!("P{} WINS", w + 1)).unwrap_or("DRAW".into()), Color::Yellow))
                }
            }
            Phase::MatchOver { winner } => {
                self.text_center(self.w as i32 / 2, row + 9, "[Enter] rematch", Color::White, true);
                Some((winner.map(|w| format!("P{} WINS THE MATCH", w + 1)).unwrap_or("DRAW GAME".into()), Color::Yellow))
            }
            Phase::Fight if g.flash > 0 => Some(("SUPER!".into(), Color::Yellow)),
            _ => None,
        };
        if let Some((t, c)) = text {
            let w = big_width(&t);
            self.big_text(self.w as i32 / 2 - w / 2, row, &t, c);
        }
    }

    /// 5x7 bitmap text, each font pixel = 2 columns x 1 row (square on screen).
    fn big_text(&mut self, x: i32, y: i32, s: &str, color: Color) {
        let mut cx = x;
        for ch in s.chars() {
            for (r, bits) in font(ch).iter().enumerate() {
                for c in 0..5 {
                    if bits & (0b10000 >> c) != 0 {
                        self.put(cx + c * 2, y + r as i32, '█', color, false);
                        self.put(cx + c * 2 + 1, y + r as i32, '█', color, false);
                    }
                }
            }
            cx += 12;
        }
    }

    fn flush(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.full_redraw {
            queue!(out, SetAttribute(Attribute::Reset), Clear(ClearType::All))?;
        }
        let (mut cur_fg, mut cur_bg, mut cur_bold) = (None, None, None);
        let mut last_pos: Option<(u16, u16)> = None;
        for y in 0..self.h {
            for x in 0..self.w {
                let i = y as usize * self.w as usize + x as usize;
                let c = self.cells[i];
                if !self.full_redraw && c == self.prev[i] {
                    continue;
                }
                if last_pos != Some((x, y)) {
                    queue!(out, MoveTo(x, y))?;
                }
                if cur_bold != Some(c.bold) {
                    queue!(out, SetAttribute(if c.bold { Attribute::Bold } else { Attribute::NormalIntensity }))?;
                    cur_bold = Some(c.bold);
                    cur_fg = None;
                }
                if cur_fg != Some(c.fg) {
                    queue!(out, SetForegroundColor(c.fg))?;
                    cur_fg = Some(c.fg);
                }
                if cur_bg != Some(c.bg) {
                    queue!(out, SetBackgroundColor(c.bg))?;
                    cur_bg = Some(c.bg);
                }
                queue!(out, Print(c.ch))?;
                last_pos = Some((x + 1, y));
            }
        }
        queue!(out, SetAttribute(Attribute::Reset))?;
        out.flush()?;
        std::mem::swap(&mut self.cells, &mut self.prev);
        self.full_redraw = false;
        Ok(())
    }

    /// Plain-text dump of the last drawn frame (for debugging / snapshots).
    pub fn text_dump(&self) -> String {
        let mut s = String::new();
        for y in 0..self.h as usize {
            let row: String = self.prev[y * self.w as usize..(y + 1) * self.w as usize].iter().map(|c| c.ch).collect();
            s.push_str(row.trim_end());
            s.push('\n');
        }
        s
    }
}

fn big_width(s: &str) -> i32 {
    (s.chars().count() as i32 * 12 - 2).max(0)
}

/// 5x7 bitmap font for banners / timer / combo counter.
fn font(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        _ => [0; 7],
    }
}

fn pose(f: &Fighter, frame: u64) -> &'static str {
    use MoveId::*;
    match f.action {
        Action::Stand => {
            if (frame / 40) % 2 == 0 {
                "idle0"
            } else {
                "idle1"
            }
        }
        Action::WalkF | Action::WalkB => {
            const CYCLE: [&str; 4] = ["walk0", "walk1", "walk2", "walk3"];
            let k = (f.action_age / 7) as usize % 4;
            if f.action == Action::WalkB { CYCLE[3 - k] } else { CYCLE[k] }
        }
        Action::Crouch | Action::PreJump { .. } | Action::Land { .. } => "crouch",
        Action::Guard { crouch: false } => "block",
        Action::Guard { crouch: true } => "block_c",
        Action::Jump | Action::Falling { .. } => {
            if f.vy > 25 {
                "jump_rise"
            } else {
                "jump"
            }
        }
        Action::Blockstun { crouch, .. } => {
            if f.airborne() {
                "block_air"
            } else if crouch {
                "block_c"
            } else {
                "block"
            }
        }
        Action::Hitstun { crouch, .. } => {
            if crouch {
                "hit_c"
            } else {
                "hit"
            }
        }
        Action::AirHit { .. } | Action::Thrown { .. } => "airhit",
        Action::Knockdown { f: n } => {
            if n < 10 {
                "crouch"
            } else {
                "down"
            }
        }
        Action::Ko => {
            if f.airborne() {
                "airhit"
            } else {
                "down"
            }
        }
        Action::Win => "win",
        Action::Throwing { .. } => "throw",
        Action::Attack { mv, f: n } => {
            let d = mv.data();
            // windup -> strike (held through active + first half of recovery) -> windup
            let striking = n >= d.startup && n < d.startup + d.active + d.recovery / 2;
            let wind = |w: &'static str, s: &'static str| if striking { s } else { w };
            match mv {
                SLp => wind("punch_wind", "punch_l"),
                SMp => wind("punch_wind", "punch_m"),
                SHp => wind("punch_wind", "punch_h"),
                SLk => wind("kick_wind", "kick_l"),
                SMk => wind("kick_wind", "kick_m"),
                SHk => wind("kick_wind", "kick_h"),
                CLp => wind("crouch", "cpunch_l"),
                CMp => wind("crouch", "cpunch_m"),
                CHp => wind("crouch", "cupper"),
                CLk => wind("crouch", "ckick_l"),
                CMk => wind("crouch", "ckick_m"),
                CHk => wind("crouch", "sweep"),
                JLp | JMp | JHp => wind("jump", "jpunch"),
                JLk | JMk | JHk => wind("jump", "jkick"),
                Fireball(_) | Super(_) => {
                    if n >= d.startup {
                        "fire"
                    } else {
                        "fire_wind"
                    }
                }
                Uppercut(_) => {
                    if n >= d.startup || f.airborne() {
                        "uppercut"
                    } else {
                        "crouch"
                    }
                }
                SpinKick(_) => {
                    if n < d.startup {
                        "kick_wind"
                    } else if (n / 4) % 2 == 0 {
                        "spin_a"
                    } else {
                        "spin_b"
                    }
                }
                AlphaCounter => wind("block", "punch_h"),
            }
        }
    }
}
