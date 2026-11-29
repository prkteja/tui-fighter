//! Terminal fighting game core.
//!
//! The simulation (`game`, `fighter`, `moves`, `input`) is fully deterministic
//! and has no I/O, so it can be driven headless (see `env::Env`) for RL.

/// Bump whenever a change alters game dynamics, observations, actions or
/// rewards. Results are only comparable within one ENV_VERSION.
pub const ENV_VERSION: u32 = 1;

pub mod bot;
pub mod env;
pub mod fighter;
pub mod game;
pub mod input;
pub mod moves;

pub use game::{Config, Event, Game, Phase};
pub use input::Input;
