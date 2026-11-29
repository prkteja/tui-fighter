mod frontend;

use std::io::{self, Write};
use std::time::{Duration, Instant};

use crossterm::{
    cursor,
    event::{
        self, Event as TermEvent, KeyCode, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
        PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    execute, terminal,
};

use frontend::{agent::ExternalAgent, keys::Keys, render::Renderer};
use sf::{bot::Bot, Config, Game};

struct Opts {
    cpu: [bool; 2],
    agents: [Option<String>; 2],
    agent_skip: u32,
    level: u8,
    hitboxes: bool,
}

fn parse_args() -> Opts {
    let mut o = Opts { cpu: [false, false], agents: [None, None], agent_skip: 4, level: 1, hitboxes: false };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--cpu" => o.cpu[1] = true,
            "--cpu1" => o.cpu[0] = true,
            "--watch" => o.cpu = [true, true],
            "--level" => o.level = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--hitboxes" => o.hitboxes = true,
            "--agent1" => o.agents[0] = args.next(),
            "--agent2" => o.agents[1] = args.next(),
            "--agent-skip" => o.agent_skip = args.next().and_then(|s| s.parse().ok()).unwrap_or(4),
            "-h" | "--help" => {
                println!(
                    "usage: sf [--cpu] [--cpu1] [--watch] [--level 0|1|2] [--hitboxes] [--agent1 CMD] [--agent2 CMD]\n\
                     \n  --cpu      P2 is controlled by the CPU\
                     \n  --cpu1     P1 is controlled by the CPU\
                     \n  --watch    CPU vs CPU\
                     \n  --level N  CPU difficulty (0 easy, 1 normal, 2 hard)\
                     \n  --hitboxes show hurtboxes (blue), hitboxes (red), projectiles (magenta)\
                     \n  --agent1/2 CMD  let an external program play P1/P2 (stdin: obs line, stdout: action index)\
                     \n  --agent-skip N  frames per agent decision (default 4, match training frame_skip)"
                );
                std::process::exit(0);
            }
            other => eprintln!("ignoring unknown argument {other}"),
        }
    }
    o
}

fn restore_terminal(enhanced: bool) {
    let mut out = io::stdout();
    if enhanced {
        let _ = execute!(out, PopKeyboardEnhancementFlags);
    }
    let _ = execute!(out, cursor::Show, terminal::LeaveAlternateScreen);
    let _ = terminal::disable_raw_mode();
}

/// `sf --dump F1,F2,...`: simulate CPU vs CPU headless and print frames as text.
fn dump(frames: &str) {
    let want: Vec<u64> = frames.split(',').filter_map(|s| s.parse().ok()).collect();
    let mut game = Game::new(Config::default());
    let mut bots = [Bot::new(1, 1), Bot::new(2, 1)];
    let mut r = Renderer::new();
    r.hitboxes = std::env::args().any(|a| a == "--hitboxes");
    let last = want.iter().copied().max().unwrap_or(0);
    while game.frame < last {
        let i = [bots[0].act(&game, 0), bots[1].act(&game, 1)];
        game.step(i);
        if want.contains(&game.frame) {
            r.draw(&mut io::sink(), &game, (300, 100), "").unwrap();
            println!("--- frame {} ---\n{}", game.frame, r.text_dump());
        }
    }
}

fn main() -> io::Result<()> {
    if let Some(pos) = std::env::args().position(|a| a == "--dump") {
        dump(&std::env::args().nth(pos + 1).unwrap_or_default());
        return Ok(());
    }
    let opts = parse_args();
    terminal::enable_raw_mode()?;
    let enhanced = terminal::supports_keyboard_enhancement().unwrap_or(false);
    let mut out = io::BufWriter::with_capacity(1 << 16, io::stdout());
    execute!(out, terminal::EnterAlternateScreen, cursor::Hide)?;
    if enhanced {
        execute!(
            out,
            PushKeyboardEnhancementFlags(
                KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
                    | KeyboardEnhancementFlags::REPORT_EVENT_TYPES
                    | KeyboardEnhancementFlags::REPORT_ALL_KEYS_AS_ESCAPE_CODES
            )
        )?;
    }
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal(enhanced);
        default_hook(info);
    }));

    let result = run(&mut out, enhanced, opts);
    drop(out);
    restore_terminal(enhanced);
    result
}

/// Try to resize the terminal to the recommended size; if the terminal
/// ignores the request, ask the user to enlarge it. Returns None on quit.
fn ensure_size(out: &mut impl Write, renderer: &mut Renderer) -> io::Result<Option<(u16, u16)>> {
    use frontend::render::{MIN_H, MIN_W, WANT_H};
    let mut size = terminal::size()?;
    if size.1 < WANT_H || size.0 < MIN_W {
        // xterm window-ops resize request (honoured by xterm, some others; ignored by most)
        let want_w = size.0.max(MIN_W);
        write!(out, "\x1b[8;{};{}t", WANT_H.max(size.1), want_w)?;
        out.flush()?;
        let until = Instant::now() + Duration::from_millis(400);
        while Instant::now() < until {
            if event::poll(Duration::from_millis(50))? {
                let _ = event::read()?; // drain resize events; size is re-queried below
            }
        }
        size = terminal::size()?;
    }
    while size.0 < MIN_W || size.1 < MIN_H {
        let lines = vec![
            "Terminal too small".to_string(),
            String::new(),
            format!("current {} x {}   need at least {} x {}   (recommended {} rows)", size.0, size.1, MIN_W, MIN_H, WANT_H),
            String::new(),
            "Enlarge / maximise the window, or zoom out (alacritty / kitty / foot: Ctrl + minus).".to_string(),
            "This screen updates live and the game starts automatically once it fits.".to_string(),
            String::new(),
            "Enter: play anyway (picture will be clipped)     Esc: quit".to_string(),
        ];
        renderer.draw_message(out, size, &lines)?;
        if event::poll(Duration::from_millis(100))? {
            match event::read()? {
                TermEvent::Key(k) if k.kind == KeyEventKind::Press => match k.code {
                    KeyCode::Enter => break,
                    KeyCode::Esc => return Ok(None),
                    KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(None),
                    _ => {}
                },
                _ => {}
            }
        }
        size = terminal::size()?;
    }
    Ok(Some(size))
}

fn run(out: &mut impl Write, enhanced: bool, opts: Opts) -> io::Result<()> {
    let mut game = Game::new(Config::default());
    let mut keys = Keys::new(enhanced);
    let mut renderer = Renderer::new();
    renderer.hitboxes = opts.hitboxes;
    let mut cpu = opts.cpu;
    let mut bots = [Bot::new(1, opts.level), Bot::new(2, opts.level)];
    let mut agents: [Option<ExternalAgent>; 2] = [None, None];
    for p in 0..2 {
        if let Some(cmd) = &opts.agents[p] {
            agents[p] = Some(ExternalAgent::spawn(cmd, opts.agent_skip, &format!("tui-fighter-agent{}.log", p + 1))?);
        }
    }
    let mut paused = false;

    let frame = Duration::from_nanos(1_000_000_000 / 60);
    let mut next = Instant::now();
    let mut size = match ensure_size(out, &mut renderer)? {
        Some(s) => s,
        None => return Ok(()),
    };
    let fallback_note = if enhanced {
        ""
    } else {
        "No key-release support in this terminal: held keys are guessed. Use kitty/foot/alacritty/wezterm for proper 2P."
    };

    loop {
        // Gather input until the next frame is due.
        loop {
            let now = Instant::now();
            let timeout = next.saturating_duration_since(now);
            if !event::poll(timeout)? {
                break;
            }
            match event::read()? {
                TermEvent::Key(k) => {
                    let press = k.kind == KeyEventKind::Press;
                    if press {
                        match k.code {
                            KeyCode::Esc => return Ok(()),
                            KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
                            KeyCode::F(1) => renderer.hitboxes = !renderer.hitboxes,
                            KeyCode::F(2) => {
                                cpu[1] = !cpu[1];
                            }
                            KeyCode::Char('p') => paused = !paused,
                            KeyCode::Enter if game.done() => game.reset(),
                            _ => {}
                        }
                    }
                    keys.handle(&k);
                }
                TermEvent::Resize(w, h) => size = (w, h),
                _ => {}
            }
        }

        let mut inputs = keys.frame_inputs();
        for p in 0..2 {
            if let Some(a) = agents[p].as_mut() {
                inputs[p] = a.act(&game, p)?;
            } else if cpu[p] {
                inputs[p] = bots[p].act(&game, p);
            }
        }
        if !paused {
            game.step(inputs);
            if cpu == [true, true] && game.done() {
                game.reset();
            }
        }

        let mut status = String::new();
        if paused {
            status.push_str("PAUSED (P to resume)  ");
        }
        if cpu[0] || cpu[1] {
            status.push_str(&format!("CPU: {}{}  ", if cpu[0] { "P1 " } else { "" }, if cpu[1] { "P2" } else { "" }));
        }
        status.push_str(fallback_note);
        renderer.draw(out, &game, size, &status)?;

        next += frame;
        let now = Instant::now();
        if now > next + frame * 4 {
            next = now; // fell far behind (e.g. suspended); don't fast-forward
        }
    }
}
