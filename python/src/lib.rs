//! Python bindings: a batched, auto-resetting environment for RL.
//!
//! ```python
//! import numpy as np, tui_fighter as tf
//! env = tf.VecEnv(num_envs=64, opponent="bot", bot_level=1, frame_skip=4, seed=0)
//! obs = env.reset()                                   # (64, OBS_SIZE) float32
//! obs, rew, done, result = env.step(np.zeros(64, dtype=np.int64))
//! ```
//!
//! `opponent="bot"`: you control player 0, the built-in scripted bot plays
//!   player 1. Arrays are (N, ...).
//! `opponent="none"`: you control both players (self-play). Actions are
//!   (N, 2); observations (N, 2, OBS_SIZE); rewards (N, 2).
//!
//! Finished matches reset automatically; the returned observation is then the
//! first observation of the new match. `result` is +1 / -1 / 0 (win / loss /
//! draw-or-not-done) from player 0's perspective.

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sf::bot::Bot;
use sf::env::{Env, OBS_SIZE, observe};
use sf::game::Phase;
use sf::{Config, Input};

#[derive(Clone, Copy, PartialEq)]
enum Opponent {
    Bot,
    None,
}

#[pyclass(unsendable)]
struct VecEnv {
    envs: Vec<Env>,
    bots: Vec<Bot>,
    opponent: Opponent,
    frame_skip: u32,
    seed: u64,
    episodes: u64,
}

fn make_env(fast: bool) -> Env {
    Env::new(if fast { Config::fast() } else { Config::default() }, 1)
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (num_envs, opponent="bot", bot_level=1, frame_skip=4, seed=0, fast=true))]
    fn new(num_envs: usize, opponent: &str, bot_level: u8, frame_skip: u32, seed: u64, fast: bool) -> PyResult<Self> {
        let opponent = match opponent {
            "bot" => Opponent::Bot,
            "none" | "self" => Opponent::None,
            o => return Err(PyValueError::new_err(format!("unknown opponent {o:?} (use 'bot' or 'none')"))),
        };
        if num_envs == 0 || frame_skip == 0 {
            return Err(PyValueError::new_err("num_envs and frame_skip must be >= 1"));
        }
        Ok(VecEnv {
            envs: (0..num_envs).map(|_| make_env(fast)).collect(),
            bots: (0..num_envs).map(|i| Bot::new(seed.wrapping_mul(1_000_003).wrapping_add(i as u64 + 1), bot_level)).collect(),
            opponent,
            frame_skip,
            seed,
            episodes: 0,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn obs_size(&self) -> usize {
        OBS_SIZE
    }

    #[getter]
    fn num_actions(&self) -> usize {
        Input::DISCRETE_ACTIONS
    }

    /// Total finished matches since construction.
    #[getter]
    fn episodes(&self) -> u64 {
        self.episodes
    }

    fn reset<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f32>> {
        for (i, e) in self.envs.iter_mut().enumerate() {
            e.game.reset();
            self.bots[i] = Bot::new(self.seed.wrapping_mul(1_000_003).wrapping_add(i as u64 + 1), self.bots[i].level);
        }
        self.obs(py)
    }

    /// Current observations without stepping.
    fn obs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f32>> {
        let n = self.envs.len();
        match self.opponent {
            Opponent::Bot => {
                let mut a = Array2::<f32>::zeros((n, OBS_SIZE));
                for (i, e) in self.envs.iter().enumerate() {
                    a.row_mut(i).assign(&Array1::from(observe(&e.game, 0)));
                }
                a.into_dyn().into_pyarray(py)
            }
            Opponent::None => {
                let mut a = Array3::<f32>::zeros((n, 2, OBS_SIZE));
                for (i, e) in self.envs.iter().enumerate() {
                    for p in 0..2 {
                        let o = observe(&e.game, p);
                        for (k, v) in o.into_iter().enumerate() {
                            a[[i, p, k]] = v;
                        }
                    }
                }
                a.into_dyn().into_pyarray(py)
            }
        }
    }

    /// Step all envs by `frame_skip` frames. Returns (obs, reward, done, result).
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArrayDyn<'py, i64>,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f32>>, Bound<'py, PyArrayDyn<f32>>, Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<i8>>)> {
        let n = self.envs.len();
        let shape = actions.shape().to_vec();
        let want: Vec<usize> = if self.opponent == Opponent::Bot { vec![n] } else { vec![n, 2] };
        if shape != want {
            return Err(PyValueError::new_err(format!("actions must have shape {want:?}, got {shape:?}")));
        }
        let acts = actions.as_slice()?;
        let na = Input::DISCRETE_ACTIONS as i64;
        if let Some(bad) = acts.iter().find(|&&a| a < 0 || a >= na) {
            return Err(PyValueError::new_err(format!("action {bad} out of range 0..{na}")));
        }

        let mut rew = Array2::<f32>::zeros((n, 2));
        let mut done = vec![false; n];
        let mut result = vec![0i8; n];
        for i in 0..n {
            let env = &mut self.envs[i];
            for _ in 0..self.frame_skip {
                let f0 = env.game.fighters[0].facing;
                let f1 = env.game.fighters[1].facing;
                let inputs = match self.opponent {
                    Opponent::Bot => [Input::from_discrete(acts[i] as usize, f0), self.bots[i].act(&env.game, 1)],
                    Opponent::None => [Input::from_discrete(acts[2 * i] as usize, f0), Input::from_discrete(acts[2 * i + 1] as usize, f1)],
                };
                let r = env.step_frame(inputs);
                rew[[i, 0]] += r[0];
                rew[[i, 1]] += r[1];
                if env.game.done() {
                    done[i] = true;
                    result[i] = match env.game.phase {
                        Phase::MatchOver { winner: Some(0) } => 1,
                        Phase::MatchOver { winner: Some(1) } => -1,
                        _ => 0,
                    };
                    self.episodes += 1;
                    env.game.reset();
                    break;
                }
            }
        }
        let rew = match self.opponent {
            Opponent::Bot => rew.column(0).to_owned().into_dyn(),
            Opponent::None => rew.into_dyn(),
        };
        Ok((self.obs(py), rew.into_pyarray(py), Array1::from(done).into_pyarray(py), Array1::from(result).into_pyarray(py)))
    }

    /// Match state for debugging: (health0, health1, wins0, wins1, round, frame) per env.
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let mut a = Array2::<i64>::zeros((self.envs.len(), 6));
        for (i, e) in self.envs.iter().enumerate() {
            let g = &e.game;
            let row = [g.fighters[0].health as i64, g.fighters[1].health as i64, g.wins[0] as i64, g.wins[1] as i64, g.round as i64, g.frame as i64];
            for (k, v) in row.into_iter().enumerate() {
                a[[i, k]] = v;
            }
        }
        a.into_pyarray(py)
    }
}

#[pymodule]
fn tui_fighter(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    m.add("OBS_SIZE", OBS_SIZE)?;
    m.add("NUM_ACTIONS", Input::DISCRETE_ACTIONS)?;
    m.add("ENV_VERSION", sf::ENV_VERSION)?;
    Ok(())
}
