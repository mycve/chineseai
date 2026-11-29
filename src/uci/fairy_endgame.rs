use crate::xiangqi::{Move, RuleHistoryEntry};
use std::{
    fmt::Write as _,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const DIRECTORY: &str = "data/fairy-xiangqi";
const NETWORK: &str = "xiangqi-83f16c17fe26.nnue";

#[derive(Clone, Default)]
pub(super) struct Companion(Arc<OnceLock<Option<Engine>>>);

struct Request {
    position: String,
    moves: String,
    game: u64,
    deadline: Instant,
    reply: mpsc::Sender<String>,
}

struct Engine {
    requests: mpsc::SyncSender<Request>,
    child: Child,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn coordinate(mv: Move) -> String {
    let file = |sq: u8| char::from(b'a' + sq % 9);
    let rank = |sq: u8| 10 - sq / 9;
    format!(
        "{}{}{}{}",
        file(mv.from),
        rank(mv.from),
        file(mv.to),
        rank(mv.to)
    )
}

fn wait_for(reader: &mut impl BufRead, word: &str) -> std::io::Result<String> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        let mut words = line.split_whitespace();
        if words.next() == Some(word) {
            return Ok(words.next().unwrap_or_default().to_owned());
        }
    }
}

impl Engine {
    fn open() -> Option<Self> {
        let dir = Path::new(DIRECTORY);
        if !dir.join(NETWORK).is_file() {
            return None;
        }
        let exe = dir
            .join(format!("fairy-stockfish{}", std::env::consts::EXE_SUFFIX))
            .canonicalize()
            .ok()?;
        let mut child = Command::new(exe)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut writer = BufWriter::new(child.stdin.take()?);
        let mut reader = BufReader::new(child.stdout.take()?);
        let (sender, requests) = mpsc::sync_channel::<Request>(0);
        let (ready, startup) = mpsc::channel();
        std::thread::spawn(move || -> std::io::Result<()> {
            writeln!(writer, "uci")?;
            writer.flush()?;
            wait_for(&mut reader, "uciok")?;
            writeln!(writer, "setoption name UCI_Variant value xiangqi")?;
            writeln!(writer, "setoption name Use NNUE value true")?;
            writeln!(writer, "setoption name EvalFile value {NETWORK}")?;
            writeln!(writer, "setoption name Threads value 1")?;
            writeln!(writer, "setoption name Hash value 16")?;
            writeln!(writer, "isready")?;
            writer.flush()?;
            wait_for(&mut reader, "readyok")?;
            if ready.send(()).is_err() {
                return Ok(());
            }
            let mut game = None;
            for request in requests {
                if game != Some(request.game) {
                    writeln!(writer, "ucinewgame\nisready")?;
                    writer.flush()?;
                    wait_for(&mut reader, "readyok")?;
                    game = Some(request.game);
                }
                let ms = request
                    .deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis()
                    .saturating_sub(8);
                if ms < 35 {
                    continue;
                }
                writeln!(
                    writer,
                    "{}\ngo movetime {ms} searchmoves {}",
                    request.position, request.moves
                )?;
                writer.flush()?;
                let best = wait_for(&mut reader, "bestmove")?;
                let _ = request.reply.send(best);
            }
            Ok(())
        });
        let engine = Self {
            requests: sender,
            child,
        };
        startup.recv_timeout(Duration::from_secs(3)).ok()?;
        Some(engine)
    }
}

impl Companion {
    pub(super) fn init(&self) {
        self.0.get_or_init(Engine::open);
    }

    pub(super) fn choose(
        &self,
        origin: &str,
        history: &[RuleHistoryEntry],
        legal: &[Move],
        game: u64,
        deadline: Instant,
        stop: &AtomicBool,
    ) -> Option<Move> {
        let engine = self.0.get()?.as_ref()?;
        if legal.len() < 2
            || deadline.saturating_duration_since(Instant::now()) < Duration::from_millis(53)
        {
            return None;
        }
        let mut command = format!("position fen {origin}");
        if history.iter().any(|e| e.mv.is_some()) {
            command.push_str(" moves");
            for mv in history.iter().filter_map(|e| e.mv) {
                write!(command, " {}", coordinate(mv)).expect("string write");
            }
        }
        let tokens: Vec<_> = legal.iter().copied().map(coordinate).collect();
        let (reply, response) = mpsc::channel();
        engine
            .requests
            .try_send(Request {
                position: command,
                moves: tokens.join(" "),
                game,
                deadline,
                reply,
            })
            .ok()?;
        while !stop.load(Ordering::Relaxed) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining <= Duration::from_millis(2) {
                break;
            }
            match response.recv_timeout(
                remaining
                    .saturating_sub(Duration::from_millis(2))
                    .min(Duration::from_millis(5)),
            ) {
                Ok(best) => return tokens.iter().position(|m| *m == best).map(|i| legal[i]),
                Err(mpsc::RecvTimeoutError::Timeout) => (),
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn converts_edge_ranks_for_the_companion() {
        for (native, remote) in [("a0i9", "a1i10"), ("i9a0", "i10a1"), ("f6d5", "f7d6")] {
            assert_eq!(coordinate(Move::from_uci(native).unwrap()), remote);
        }
    }
}
