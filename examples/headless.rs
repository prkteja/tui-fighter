//! Headless RL-style loop: random agent vs scripted bot, measuring throughput.
//! cargo run --release --example headless

use std::time::Instant;

use sf::bot::Bot;
use sf::env::{Env, OBS_SIZE};
use sf::{Config, Input};

fn main() {
    let mut env = Env::new(Config::fast(), 1);
    let mut bot = Bot::new(42, 1);
    let mut rng: u64 = 0x1234_5678;
    let mut rand_action = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % Input::DISCRETE_ACTIONS as u64) as usize
    };

    let mut obs = env.reset();
    assert_eq!(obs[0].len(), OBS_SIZE);
    let (mut frames, mut episodes, mut ret) = (0u64, 0u32, 0f32);
    let mut bot_wins = 0;
    let t = Instant::now();
    while episodes < 200 {
        let a0 = rand_action();
        // The bot produces raw inputs; step frame-by-frame.
        let i1 = bot.act(&env.game, 1);
        let i0 = Input::from_discrete(a0, env.game.fighters[0].facing);
        let r = env.step_frame([i0, i1]);
        ret += r[0];
        frames += 1;
        if env.game.done() {
            if let sf::Phase::MatchOver { winner: Some(1) } = env.game.phase {
                bot_wins += 1;
            }
            episodes += 1;
            obs = env.reset();
        }
    }
    let _ = obs;
    let secs = t.elapsed().as_secs_f64();
    println!("obs size: {OBS_SIZE}");
    println!("{episodes} matches, {frames} frames in {secs:.2}s = {:.0} frames/s ({:.0}x realtime)", frames as f64 / secs, frames as f64 / secs / 60.0);
    println!("random agent mean return {:.2}; bot won {bot_wins}/{episodes}", ret / episodes as f32);
}
