use sf::fighter::Action;
use sf::input::{self, Input};
use sf::{Config, Event, Game};

fn game_at(dist: i32) -> Game {
    let mut g = Game::new(Config::fast());
    g.fighters[0].x = sf::game::ARENA_W / 2 - dist / 2;
    g.fighters[1].x = sf::game::ARENA_W / 2 + dist / 2;
    g
}

/// Relative-direction input for player p.
fn rel(g: &Game, p: usize, dir: u8, btn: u16) -> Input {
    Input::from_numpad(dir, btn, g.fighters[p].facing)
}

fn run(g: &mut Game, frames: usize, mut f: impl FnMut(&Game, usize) -> [Input; 2]) -> Vec<Event> {
    let mut ev = vec![];
    for i in 0..frames {
        let inp = f(g, i);
        ev.extend_from_slice(g.step(inp));
    }
    ev
}

fn hits(ev: &[Event], attacker: usize) -> usize {
    ev.iter().filter(|e| matches!(e, Event::Hit { attacker: a, .. } if *a == attacker)).count()
}
fn blocks(ev: &[Event], attacker: usize) -> usize {
    ev.iter().filter(|e| matches!(e, Event::Block { attacker: a, .. } if *a == attacker)).count()
}

#[test]
fn jab_hits_and_is_blocked_when_holding_back() {
    let mut g = game_at(300);
    let ev = run(&mut g, 30, |g, i| [if i == 0 { rel(g, 0, 5, input::LP) } else { Input::NONE }, Input::NONE]);
    assert_eq!(hits(&ev, 0), 1);
    assert!(g.fighters[1].health < 1000);

    let mut g = game_at(300);
    let ev = run(&mut g, 30, |g, i| [if i == 0 { rel(g, 0, 5, input::LP) } else { Input::NONE }, rel(g, 1, 4, 0)]);
    assert_eq!(hits(&ev, 0), 0);
    assert_eq!(blocks(&ev, 0), 1);
    assert_eq!(g.fighters[1].health, 1000);
}

#[test]
fn low_must_be_blocked_crouching() {
    let mut g = game_at(300);
    let ev = run(&mut g, 30, |g, i| [if i == 0 { rel(g, 0, 2, input::LK) } else { rel(g, 0, 2, 0) }, rel(g, 1, 4, 0)]);
    assert_eq!(hits(&ev, 0), 1, "standing block should lose to a low");

    let mut g = game_at(300);
    let ev = run(&mut g, 30, |g, i| [if i == 0 { rel(g, 0, 2, input::LK) } else { rel(g, 0, 2, 0) }, rel(g, 1, 1, 0)]);
    assert_eq!(blocks(&ev, 0), 1);
}

#[test]
fn jump_in_is_overhead() {
    // jump forward, press HK on the way down; defender crouch-blocks -> hit
    for (def_dir, expect_hit) in [(1u8, true), (4u8, false)] {
        let mut g = game_at(650);
        let ev = run(&mut g, 70, |g, i| {
            let a = match i {
                0 => rel(g, 0, 9, 0),
                22 => rel(g, 0, 5, input::HK),
                _ => Input::NONE,
            };
            [a, rel(g, 1, def_dir, 0)]
        });
        assert_eq!(hits(&ev, 0) == 1, expect_hit, "def_dir {def_dir}: {ev:?}");
    }
}

fn qcf(g: &Game, p: usize, i: usize, start: usize, btn: u16) -> Input {
    match i.wrapping_sub(start) {
        0 | 1 => rel(g, p, 2, 0),
        2 | 3 => rel(g, p, 3, 0),
        4 => rel(g, p, 6, btn),
        _ => Input::NONE,
    }
}

#[test]
fn fireball_travels_and_hits() {
    let mut g = game_at(1500);
    let mut saw_proj = false;
    let ev = run(&mut g, 150, |g, i| {
        saw_proj |= !g.projectiles.is_empty();
        [qcf(g, 0, i, 0, input::HP), Input::NONE]
    });
    assert!(saw_proj);
    assert_eq!(hits(&ev, 0), 1);
    assert_eq!(g.fighters[1].health, 1000 - 80);
}

#[test]
fn fireballs_cancel_each_other() {
    let mut g = game_at(1800);
    let ev = run(&mut g, 150, |g, i| [qcf(g, 0, i, 0, input::MP), qcf(g, 1, i, 0, input::MP)]);
    assert_eq!(hits(&ev, 0) + hits(&ev, 1), 0);
    assert!(g.projectiles.is_empty());
}

#[test]
fn uppercut_anti_airs_and_knocks_down() {
    let mut g = game_at(700);
    let mut knocked = false;
    let ev = run(&mut g, 90, |g, i| {
        knocked |= matches!(g.fighters[0].action, Action::Knockdown { .. });
        let p1 = if i == 0 { rel(g, 0, 9, 0) } else { Input::NONE };
        let p2 = match i {
            16 | 17 => rel(g, 1, 6, 0),
            18 | 19 => rel(g, 1, 2, 0),
            20 => rel(g, 1, 3, input::HP),
            _ => Input::NONE,
        };
        [p1, p2]
    });
    assert_eq!(hits(&ev, 1), 1, "{ev:?}");
    assert!(knocked);
}

#[test]
fn chain_combo_light_medium_heavy() {
    let mut g = game_at(260);
    let ev = run(&mut g, 60, |g, i| {
        let b = match i {
            0 => input::LP,
            9 => input::MP,
            21 => input::HP,
            _ => 0,
        };
        [rel(g, 0, 5, b), Input::NONE]
    });
    let max_combo = ev.iter().filter_map(|e| if let Event::Hit { combo, .. } = e { Some(*combo) } else { None }).max();
    assert_eq!(max_combo, Some(3), "{ev:?}");
}

#[test]
fn throw_and_tech() {
    let mut g = game_at(200);
    let ev = run(&mut g, 40, |g, i| [if i == 0 { rel(g, 0, 6, input::HP) } else { Input::NONE }, Input::NONE]);
    assert!(ev.iter().any(|e| matches!(e, Event::Throw { attacker: 0 })));
    assert_eq!(g.fighters[1].health, 1000 - sf::moves::THROW_DAMAGE);

    let mut g = game_at(200);
    let ev = run(&mut g, 40, |g, i| {
        [if i == 0 { rel(g, 0, 6, input::HP) } else { Input::NONE }, if i == 2 { rel(g, 1, 5, input::HP) } else { Input::NONE }]
    });
    assert!(ev.iter().any(|e| matches!(e, Event::ThrowTech)), "{ev:?}");
    assert_eq!(g.fighters[1].health, 1000);
}

#[test]
fn super_requires_meter_and_multi_hits() {
    let motion = |g: &Game, i: usize| -> Input {
        match i {
            0 | 1 => rel(g, 0, 2, 0),
            2 | 3 => rel(g, 0, 3, 0),
            4 | 5 => rel(g, 0, 6, 0),
            6 | 7 => rel(g, 0, 2, 0),
            8 | 9 => rel(g, 0, 3, 0),
            10 => rel(g, 0, 6, input::HP),
            _ => Input::NONE,
        }
    };
    let mut g = game_at(1000);
    g.fighters[0].meter = 300;
    let ev = run(&mut g, 240, |g, i| [motion(g, i), Input::NONE]);
    assert!(ev.iter().any(|e| matches!(e, Event::SuperStart { level: 3, .. })));
    assert_eq!(g.fighters[0].meter, 0);
    assert!(hits(&ev, 0) >= 5, "{ev:?}");

    // Without meter it's just a fireball.
    let mut g = game_at(1000);
    let ev = run(&mut g, 240, |g, i| [motion(g, i), Input::NONE]);
    assert!(!ev.iter().any(|e| matches!(e, Event::SuperStart { .. })));
    assert_eq!(hits(&ev, 0), 1);
}

#[test]
fn alpha_counter_from_blockstun() {
    let mut g = game_at(300);
    g.fighters[1].meter = 100;
    let ev = run(&mut g, 60, |g, i| {
        let p1 = if i == 0 { rel(g, 0, 5, input::HP) } else { Input::NONE };
        let p2 = match i {
            0..=12 => rel(g, 1, 4, 0),
            13 => rel(g, 1, 1, 0),
            14 => rel(g, 1, 2, input::MP),
            _ => Input::NONE,
        };
        [p1, p2]
    });
    assert!(ev.iter().any(|e| matches!(e, Event::AlphaCounter { player: 1 })), "{ev:?}");
    assert_eq!(hits(&ev, 1), 1, "{ev:?}");
}

#[test]
fn deterministic_and_cloneable() {
    let mut a = sf::bot::Bot::new(7, 2);
    let mut b = sf::bot::Bot::new(8, 2);
    let mut g1 = Game::new(Config::fast());
    let mut log = vec![];
    for _ in 0..5000 {
        let i = [a.act(&g1, 0), b.act(&g1, 1)];
        log.push(i);
        g1.step(i);
    }
    let mut g2 = Game::new(Config::fast());
    for i in &log {
        g2.step(*i);
    }
    assert_eq!(format!("{:?}", g1.fighters), format!("{:?}", g2.fighters));
}

#[test]
fn bots_finish_matches() {
    let mut a = sf::bot::Bot::new(1, 1);
    let mut b = sf::bot::Bot::new(2, 1);
    let mut g = Game::new(Config::fast());
    let mut n = 0;
    while !g.done() && n < 60 * 60 * 10 {
        let i = [a.act(&g, 0), b.act(&g, 1)];
        g.step(i);
        n += 1;
    }
    assert!(g.done(), "match didn't finish: wins {:?}", g.wins);
}
