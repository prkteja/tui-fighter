//! Per-frame controller input and the motion-input buffer.
//!
//! Inputs are *absolute* (UP/DOWN/LEFT/RIGHT as on the controller). The buffer
//! stores directions *relative to facing* in numpad notation:
//!
//! ```text
//!   7 8 9      up-back   up   up-forward
//!   4 5 6      back    neutral  forward
//!   1 2 3      down-back down down-forward
//! ```

pub const UP: u16 = 1 << 0;
pub const DOWN: u16 = 1 << 1;
pub const LEFT: u16 = 1 << 2;
pub const RIGHT: u16 = 1 << 3;
pub const LP: u16 = 1 << 4;
pub const MP: u16 = 1 << 5;
pub const HP: u16 = 1 << 6;
pub const LK: u16 = 1 << 7;
pub const MK: u16 = 1 << 8;
pub const HK: u16 = 1 << 9;

pub const PUNCHES: u16 = LP | MP | HP;
pub const KICKS: u16 = LK | MK | HK;
pub const BUTTONS: u16 = PUNCHES | KICKS;
pub const DIRS: u16 = UP | DOWN | LEFT | RIGHT;

/// One frame of controller state for one player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Input(pub u16);

impl Input {
    pub const NONE: Input = Input(0);

    pub fn has(self, bits: u16) -> bool {
        self.0 & bits != 0
    }

    /// Numpad direction relative to `facing` (+1 = facing right, -1 = left).
    /// Opposing directions (SOCD) cancel to neutral on that axis.
    pub fn numpad(self, facing: i32) -> u8 {
        let up = self.has(UP) && !self.has(DOWN);
        let down = self.has(DOWN) && !self.has(UP);
        let l = self.has(LEFT) && !self.has(RIGHT);
        let r = self.has(RIGHT) && !self.has(LEFT);
        let (fwd, back) = if facing >= 0 { (r, l) } else { (l, r) };
        let col = if back { 0 } else if fwd { 2 } else { 1 };
        let row = if down { 0 } else if up { 2 } else { 1 };
        (row * 3 + col + 1) as u8
    }

    /// Build an input from a relative numpad direction plus button bits.
    /// Handy for bots / RL agents that think in forward/back terms.
    pub fn from_numpad(dir: u8, buttons: u16, facing: i32) -> Input {
        let d = dir.clamp(1, 9) - 1;
        let (row, col) = (d / 3, d % 3);
        let mut bits = buttons & BUTTONS;
        match row {
            0 => bits |= DOWN,
            2 => bits |= UP,
            _ => {}
        }
        let (fwd, back) = if facing >= 0 { (RIGHT, LEFT) } else { (LEFT, RIGHT) };
        match col {
            0 => bits |= back,
            2 => bits |= fwd,
            _ => {}
        }
        Input(bits)
    }

    /// Discrete action space for RL: 9 directions x 7 button choices = 63.
    /// `idx = (dir-1) * 7 + button`, button 0 = none, 1..=6 = LP,MP,HP,LK,MK,HK.
    pub const DISCRETE_ACTIONS: usize = 63;

    pub fn from_discrete(idx: usize, facing: i32) -> Input {
        let idx = idx % Self::DISCRETE_ACTIONS;
        let dir = (idx / 7) as u8 + 1;
        let btn = match idx % 7 {
            0 => 0,
            1 => LP,
            2 => MP,
            3 => HP,
            4 => LK,
            5 => MK,
            _ => HK,
        };
        Self::from_numpad(dir, btn, facing)
    }
}

/// Bitmask over numpad directions 1..=9 (bit n = direction n).
#[derive(Clone, Copy)]
pub struct DirSet(pub u16);

impl DirSet {
    pub const fn of(dirs: &[u8]) -> DirSet {
        let mut m = 0u16;
        let mut i = 0;
        while i < dirs.len() {
            m |= 1 << dirs[i];
            i += 1;
        }
        DirSet(m)
    }
    pub fn contains(self, d: u8) -> bool {
        self.0 & (1 << d) != 0
    }
}

pub const BUF_LEN: usize = 64;

#[derive(Clone, Copy, Default, Debug)]
struct Entry {
    dir: u8,
    pressed: u16,
}

/// Ring buffer of the last `BUF_LEN` frames of input for one fighter.
#[derive(Clone, Debug)]
pub struct InputBuffer {
    entries: [Entry; BUF_LEN],
    head: usize,
    pub held: Input,
}

impl Default for InputBuffer {
    fn default() -> Self {
        InputBuffer { entries: [Entry { dir: 5, pressed: 0 }; BUF_LEN], head: 0, held: Input::NONE }
    }
}

impl InputBuffer {
    pub fn push(&mut self, input: Input, facing: i32) {
        let pressed = input.0 & !self.held.0 & BUTTONS;
        self.head = (self.head + 1) % BUF_LEN;
        self.entries[self.head] = Entry { dir: input.numpad(facing), pressed };
        self.held = input;
    }

    fn at(&self, ago: usize) -> &Entry {
        &self.entries[(self.head + BUF_LEN - (ago % BUF_LEN)) % BUF_LEN]
    }

    pub fn dir(&self) -> u8 {
        self.at(0).dir
    }

    /// Buttons newly pressed within the last `window` frames (not yet consumed).
    pub fn pressed(&self, window: usize) -> u16 {
        (0..window.min(BUF_LEN)).fold(0, |acc, i| acc | self.at(i).pressed)
    }

    /// Mark the given buttons as used so the same press doesn't trigger twice.
    pub fn consume(&mut self, bits: u16, window: usize) {
        for i in 0..window.min(BUF_LEN) {
            let idx = (self.head + BUF_LEN - i) % BUF_LEN;
            self.entries[idx].pressed &= !bits;
        }
    }

    /// Search backwards for `seq` (in chronological order) within `window`
    /// frames. The final element must have been input within `last_within`
    /// frames. Returns how many frames ago the final element occurred.
    pub fn motion(&self, seq: &[DirSet], window: usize, last_within: usize) -> Option<usize> {
        let mut need = seq.len();
        let mut last_at = None;
        for i in 0..window.min(BUF_LEN) {
            let d = self.at(i).dir;
            if seq[need - 1].contains(d) {
                if need == seq.len() {
                    if i > last_within {
                        return None;
                    }
                    last_at = Some(i);
                }
                need -= 1;
                if need == 0 {
                    return last_at;
                }
            }
        }
        None
    }
}

// Common motions.
pub const QCF: [DirSet; 3] = [DirSet::of(&[2]), DirSet::of(&[3]), DirSet::of(&[6])];
pub const QCB: [DirSet; 3] = [DirSet::of(&[2]), DirSet::of(&[1]), DirSet::of(&[4])];
pub const DP: [DirSet; 3] = [DirSet::of(&[6]), DirSet::of(&[2, 1]), DirSet::of(&[3])];
pub const QCF2: [DirSet; 6] = [
    DirSet::of(&[2]),
    DirSet::of(&[3]),
    DirSet::of(&[6]),
    DirSet::of(&[2]),
    DirSet::of(&[3]),
    DirSet::of(&[6]),
];
/// Alpha Counter motion (from a blocking position): back, down-back, down.
pub const ALPHA: [DirSet; 3] = [DirSet::of(&[4]), DirSet::of(&[1]), DirSet::of(&[2])];

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(buf: &mut InputBuffer, dirs: &[u8]) {
        for &d in dirs {
            buf.push(Input::from_numpad(d, 0, 1), 1);
        }
    }

    #[test]
    fn numpad_roundtrip() {
        for f in [1, -1] {
            for d in 1..=9 {
                assert_eq!(Input::from_numpad(d, 0, f).numpad(f), d);
            }
        }
    }

    #[test]
    fn qcf_detected() {
        let mut b = InputBuffer::default();
        feed(&mut b, &[5, 2, 2, 3, 6, 6]);
        assert!(b.motion(&QCF, 20, 6).is_some());
        assert!(b.motion(&QCB, 20, 6).is_none());
    }

    #[test]
    fn dp_vs_qcf_recency() {
        let mut b = InputBuffer::default();
        feed(&mut b, &[6, 2, 3]);
        let dp = b.motion(&DP, 20, 6);
        assert_eq!(dp, Some(0));
    }

    #[test]
    fn press_edges() {
        let mut b = InputBuffer::default();
        b.push(Input(LP), 1);
        b.push(Input(LP), 1);
        assert_eq!(b.pressed(1), 0);
        assert_eq!(b.pressed(2), LP);
        b.consume(LP, 4);
        assert_eq!(b.pressed(4), 0);
    }
}
