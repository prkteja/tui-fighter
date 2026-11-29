//! External agents over stdin/stdout, so any trained policy can play in the TUI.
//!
//! Every `skip` frames the game writes the player's observation (see
//! `sf::env::observe`) as one line of space-separated floats and reads back one
//! line with a discrete action index (see `Input::from_discrete`). The action
//! is held until the next query, matching the frame-skip used in training.

use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use sf::env::observe;
use sf::{Game, Input};

pub struct ExternalAgent {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    skip: u32,
    counter: u32,
    last: usize,
    line: String,
}

impl ExternalAgent {
    pub fn spawn(cmd: &str, skip: u32, log_name: &str) -> io::Result<ExternalAgent> {
        // stderr goes to a log file so it can't scribble over the TUI
        let log = std::fs::File::create(std::env::temp_dir().join(log_name))?;
        let mut child = Command::new("sh")
            .arg("-c")
            // `exec` so killing the child kills the agent itself, not just the shell
            .arg(format!("exec {cmd}"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log))
            .spawn()?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
        Ok(ExternalAgent { child, stdin, stdout, skip: skip.max(1), counter: 0, last: 0, line: String::new() })
    }

    pub fn act(&mut self, g: &Game, p: usize) -> io::Result<Input> {
        if self.counter % self.skip == 0 {
            let obs = observe(g, p);
            let mut s = String::with_capacity(obs.len() * 8);
            for (i, v) in obs.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(&format!("{v:.5}"));
            }
            s.push('\n');
            self.stdin.write_all(s.as_bytes())?;
            self.stdin.flush()?;
            self.line.clear();
            if self.stdout.read_line(&mut self.line)? == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "agent process exited"));
            }
            self.last = self.line.trim().parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad action {:?}: {e}", self.line.trim())))?
                % Input::DISCRETE_ACTIONS;
        }
        self.counter += 1;
        Ok(Input::from_discrete(self.last, g.fighters[p].facing))
    }
}

impl Drop for ExternalAgent {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
