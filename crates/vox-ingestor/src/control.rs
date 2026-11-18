use std::io::{self, BufRead};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionCommand {
    Pause,
    Resume,
    Stop,
}

pub trait SessionControl: Send {
    fn poll_command(&mut self) -> Option<SessionCommand>;
}

pub struct CliSessionController {
    receiver: Receiver<SessionCommand>,
}

impl CliSessionController {
    pub fn spawn() -> Self {
        let (sender, receiver) = mpsc::channel();
        spawn_stdin_listener(sender.clone());
        spawn_ctrl_c_listener(sender);
        Self { receiver }
    }
}

impl SessionControl for CliSessionController {
    fn poll_command(&mut self) -> Option<SessionCommand> {
        match self.receiver.try_recv() {
            Ok(cmd) => Some(cmd),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(SessionCommand::Stop),
        }
    }
}

pub fn parse_cli_command(input: &str, currently_paused: bool) -> Option<SessionCommand> {
    match input.trim().to_ascii_lowercase().as_str() {
        "q" | "quit" | "stop" | "exit" => Some(SessionCommand::Stop),
        "p" | "pause" => Some(if currently_paused {
            SessionCommand::Resume
        } else {
            SessionCommand::Pause
        }),
        "r" | "resume" => Some(SessionCommand::Resume),
        _ => None,
    }
}

fn spawn_stdin_listener(sender: Sender<SessionCommand>) {
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut paused = false;
        for line in stdin.lock().lines() {
            match line {
                Ok(raw) => {
                    if let Some(cmd) = parse_cli_command(&raw, paused) {
                        match cmd {
                            SessionCommand::Pause => paused = true,
                            SessionCommand::Resume => paused = false,
                            SessionCommand::Stop => {
                                let _ = sender.send(SessionCommand::Stop);
                                break;
                            }
                        }
                        if sender.send(cmd).is_err() {
                            break;
                        }
                    }
                }
                Err(_) => {
                    let _ = sender.send(SessionCommand::Stop);
                    break;
                }
            }
        }
    });
}

fn spawn_ctrl_c_listener(sender: Sender<SessionCommand>) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                let _ = sender.send(SessionCommand::Stop);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stop_commands() {
        assert_eq!(parse_cli_command("q", false), Some(SessionCommand::Stop));
        assert_eq!(parse_cli_command(" QUIT \n", true), Some(SessionCommand::Stop));
        assert_eq!(parse_cli_command("stop", false), Some(SessionCommand::Stop));
    }

    #[test]
    fn toggles_pause_and_resume() {
        assert_eq!(parse_cli_command("p", false), Some(SessionCommand::Pause));
        assert_eq!(parse_cli_command("p", true), Some(SessionCommand::Resume));
        assert_eq!(parse_cli_command("r", true), Some(SessionCommand::Resume));
    }

    #[test]
    fn ignores_unknown_commands() {
        assert_eq!(parse_cli_command("", false), None);
        assert_eq!(parse_cli_command("hello", false), None);
    }
}
