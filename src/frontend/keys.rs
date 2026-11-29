//! Keyboard state tracking for two players on one keyboard.
//!
//! Proper play needs key *release* events, which terminals only send when the
//! kitty keyboard protocol is available (kitty, foot, alacritty, wezterm,
//! ghostty, ...). Without it we fall back to guessing "held" from key-repeat.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind};
use sf::input::{self, Input};

struct Held {
    since: Instant,
    last: Instant,
    repeated: bool,
}

pub struct Keys {
    pub enhanced: bool,
    held: HashMap<KeyCode, Held>,
    /// Keys pressed since the last frame (so sub-frame taps still register).
    tapped: Vec<KeyCode>,
}

const P1: [(KeyCode, u16); 10] = [
    (KeyCode::Char('w'), input::UP),
    (KeyCode::Char('s'), input::DOWN),
    (KeyCode::Char('a'), input::LEFT),
    (KeyCode::Char('d'), input::RIGHT),
    (KeyCode::Char('r'), input::LP),
    (KeyCode::Char('t'), input::MP),
    (KeyCode::Char('y'), input::HP),
    (KeyCode::Char('f'), input::LK),
    (KeyCode::Char('g'), input::MK),
    (KeyCode::Char('h'), input::HK),
];

const P2: [(KeyCode, u16); 10] = [
    (KeyCode::Up, input::UP),
    (KeyCode::Down, input::DOWN),
    (KeyCode::Left, input::LEFT),
    (KeyCode::Right, input::RIGHT),
    (KeyCode::Char('u'), input::LP),
    (KeyCode::Char('i'), input::MP),
    (KeyCode::Char('o'), input::HP),
    (KeyCode::Char('j'), input::LK),
    (KeyCode::Char('k'), input::MK),
    (KeyCode::Char('l'), input::HK),
];

fn normalize(code: KeyCode) -> KeyCode {
    match code {
        KeyCode::Char(c) => KeyCode::Char(c.to_ascii_lowercase()),
        c => c,
    }
}

impl Keys {
    pub fn new(enhanced: bool) -> Keys {
        Keys { enhanced, held: HashMap::new(), tapped: vec![] }
    }

    pub fn handle(&mut self, ev: &KeyEvent) {
        let code = normalize(ev.code);
        let now = Instant::now();
        match ev.kind {
            KeyEventKind::Press => {
                self.tapped.push(code);
                self.held.insert(code, Held { since: now, last: now, repeated: false });
            }
            KeyEventKind::Repeat => {
                let e = self.held.entry(code).or_insert(Held { since: now, last: now, repeated: false });
                e.last = now;
                e.repeated = true;
            }
            KeyEventKind::Release => {
                self.held.remove(&code);
            }
        }
    }

    fn is_held(&self, code: KeyCode, is_dir: bool) -> bool {
        let Some(h) = self.held.get(&code) else { return false };
        if self.enhanced {
            return true;
        }
        if !is_dir {
            return false; // buttons only need the press edge in fallback mode
        }
        // Fallback: guess from OS key-repeat (initial delay ~250-600ms, then ~30ms).
        let now = Instant::now();
        if h.repeated {
            now - h.last < Duration::from_millis(90)
        } else {
            now - h.since < Duration::from_millis(520)
        }
    }

    /// Build both players' inputs for this frame and clear per-frame taps.
    pub fn frame_inputs(&mut self) -> [Input; 2] {
        let mut out = [Input::NONE; 2];
        for (p, map) in [&P1, &P2].iter().enumerate() {
            for &(code, bit) in map.iter() {
                let is_dir = bit & input::DIRS != 0;
                if self.is_held(code, is_dir) || self.tapped.contains(&code) {
                    out[p].0 |= bit;
                }
            }
        }
        if !self.enhanced {
            // In fallback mode a newer opposite direction overrides the older one.
            for (p, map) in [&P1, &P2].iter().enumerate() {
                let t = |c: KeyCode| self.held.get(&c).map(|h| h.since);
                let (u, d, l, r) = (t(map[0].0), t(map[1].0), t(map[2].0), t(map[3].0));
                if out[p].has(input::LEFT) && out[p].has(input::RIGHT) {
                    out[p].0 &= if l > r { !input::RIGHT } else { !input::LEFT };
                }
                if out[p].has(input::UP) && out[p].has(input::DOWN) {
                    out[p].0 &= if u > d { !input::DOWN } else { !input::UP };
                }
            }
        }
        self.tapped.clear();
        out
    }
}
