use crate::xiangqi::{Color, Move, Piece, PieceKind, Position, RuleHistoryEntry, RuleOutcome};
use std::{
    collections::HashSet,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock, mpsc},
    time::{Duration, Instant},
};

const DIRECTORY: &str = "data/chessdb-conversion";
static PROBE: OnceLock<Option<Probe>> = OnceLock::new();

struct Request {
    line: String,
    reply: mpsc::Sender<String>,
}
struct Probe {
    classes: HashSet<u64>,
    conversion: HashSet<u64>,
    worker: mpsc::SyncSender<Request>,
    child: Mutex<Child>,
}

fn key(sides: [u32; 2]) -> u64 {
    (u64::from(sides[0].min(sides[1])) << 32) | u64::from(sides[0].max(sides[1]))
}
fn material_key(name: &str) -> Option<u64> {
    let (left, right) = name.strip_prefix('K')?.split_once('K')?;
    let mut sides = [1, 1];
    for (side, army) in sides.iter_mut().zip([left, right]) {
        for c in army.bytes() {
            let i = b"ABRNCP".iter().position(|&piece| piece == c)? + 1;
            *side += 1 << (4 * i);
        }
    }
    Some(key(sides))
}
fn unit(piece: Piece) -> u32 {
    let slot = match piece.kind {
        PieceKind::General => 0,
        PieceKind::Advisor => 1,
        PieceKind::Elephant => 2,
        PieceKind::Rook => 3,
        PieceKind::Horse => 4,
        PieceKind::Cannon => 5,
        PieceKind::Soldier => 6,
    };
    1 << (slot * 4)
}
impl Probe {
    fn open(dir: &Path) -> Option<Self> {
        let mut classes = HashSet::new();
        let mut conversion = HashSet::new();
        for row in include_str!("many_materials.txt").lines() {
            let mut fields = row.split_whitespace();
            let name = fields.next()?;
            let Some(material) = name.strip_suffix(".lzdtm") else {
                continue;
            };
            if dir.join(name).is_file() {
                let id = material_key(material)?;
                classes.insert(id);
                if fields.nth(1) == Some("conversion") {
                    conversion.insert(id);
                }
            }
        }
        if classes.is_empty() {
            return None;
        }
        let exe = dir
            .join(format!("probe-conversion{}", std::env::consts::EXE_SUFFIX))
            .canonicalize()
            .ok()?;
        let mut child = Command::new(exe)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .ok()?;
        let mut writer = BufWriter::new(child.stdin.take()?);
        let mut reader = BufReader::new(child.stdout.take()?);
        let (ready, startup) = mpsc::channel();
        let (worker, requests) = mpsc::sync_channel::<Request>(0);
        std::thread::spawn(move || {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err()
                || line.trim() != "ready"
                || ready.send(()).is_err()
            {
                return;
            }
            for request in requests {
                line.clear();
                if writeln!(writer, "{}", request.line)
                    .and_then(|_| writer.flush())
                    .is_err()
                    || !matches!(reader.read_line(&mut line), Ok(n) if n>0)
                {
                    break;
                }
                let _ = request.reply.send(std::mem::take(&mut line));
            }
        });
        if startup.recv_timeout(Duration::from_secs(3)).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        Some(Self {
            classes,
            conversion,
            worker,
            child: Mutex::new(child),
        })
    }
    fn batch(&self, positions: &[String], deadline: Instant, conversion: bool) -> Option<Vec<i32>> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let timeout = remaining
            .saturating_sub(Duration::from_millis(3))
            .min(Duration::from_millis(if conversion { 82 } else { 18 }));
        let probe_ms = timeout
            .as_millis()
            .saturating_sub(if conversion { 7 } else { 6 });
        if probe_ms == 0 {
            return None;
        }
        let (reply, answer) = mpsc::channel();
        self.worker
            .try_send(Request {
                line: format!(
                    "{} {probe_ms}|{}",
                    if conversion { "c" } else { "m" },
                    positions.join("|")
                ),
                reply,
            })
            .ok()?;
        let result = match answer.recv_timeout(timeout) {
            Ok(s) => s,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // 单次磁盘抖动只放弃该次查表。在整个限时内不等待探针回收。
                return None;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Ok(mut child) = self.child.try_lock() {
                    let _ = child.try_wait();
                }
                return None;
            }
        };
        let scores = result
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<i32>, _>>()
            .ok()?;
        (scores.len() == positions.len()
            && scores.iter().all(|s| {
                *s == 40000
                    || (-30000..=30000).contains(s)
                    || (100000..=362143).contains(&s.unsigned_abs())
            }))
        .then_some(scores)
    }
}
pub(super) fn init() {
    PROBE.get_or_init(|| Probe::open(Path::new(DIRECTORY)));
}
fn board(pos: &Position) -> String {
    pos.to_fen()
        .split_whitespace()
        .take(2)
        .collect::<Vec<_>>()
        .join(" ")
}
pub(super) fn choose(
    pos: &Position,
    h: &[RuleHistoryEntry],
    legal: &[Move],
    deadline: Instant,
) -> Option<Move> {
    let probe = PROBE.get()?.as_ref()?;
    let count = pos.occupied_squares().count();
    if !(8..=11).contains(&count) {
        return None;
    }
    let mut sides = [0u32; 2];
    let ix = |color: Color| usize::from(color == Color::Black);
    for sq in pos.occupied_squares() {
        let pc = pos.piece_at(sq)?;
        sides[ix(pc.color)] += unit(pc);
    }
    let material = key(sides);
    if !probe.classes.contains(&material) || pos.rule_outcome_with_history(h).is_some() {
        return None;
    }
    let conversion = probe.conversion.contains(&material);
    let mut requests = vec![board(pos)];
    let mut candidates = Vec::new();
    for &mv in legal {
        let victim = pos.piece_at(mv.to as usize);
        let mut material = sides;
        if let Some(pc) = victim {
            material[ix(pc.color)] -= unit(pc);
        }
        let repeat = pos.move_repeats_history(h, mv);
        if !probe.classes.contains(&key(material)) || (!conversion && repeat) {
            continue;
        }
        let mut child = pos.clone();
        let entry = child.rule_history_entry_after_move(mv);
        child.make_move(mv);
        let mut next = h.to_vec();
        next.push(entry);
        if let Some(verdict) = child.rule_outcome_with_history(&next) {
            if verdict == RuleOutcome::Win(pos.side_to_move()) {
                return Some(mv);
            }
            continue;
        }
        let limit = child.rule60_max_ply().map_or(4096, |limit| {
            i32::from(limit) - i32::from(child.rule60_count_with_history(&next))
        });
        candidates.push((mv, limit, victim.is_some(), repeat));
        requests.push(board(&child));
    }
    if candidates.is_empty() {
        return None;
    }
    let scores = probe.batch(&requests, deadline, conversion)?;
    let (&root, children) = scores.split_first()?;
    let remaining = pos.rule60_max_ply().map_or(4096, |limit| {
        i32::from(limit) - i32::from(pos.rule60_count_with_history(h))
    });
    candidates
        .into_iter()
        .zip(children)
        .filter_map(|((mv, limit, capture, repeat), &score)| {
            let priority = priority(root, score, remaining, limit, capture, repeat, conversion)?;
            Some((mv, priority))
        })
        .min_by_key(|(_, rank)| *rank)
        .map(|(mv, _)| mv)
}

// DTC 自高位向低位依次表示转换阶段与剩余步数，DTM 只表示该表自己的距离单位。
fn priority(
    root: i32,
    child: i32,
    remaining: i32,
    child_remaining: i32,
    capture: bool,
    repeat: bool,
    conversion: bool,
) -> Option<(bool, i32, i32, bool)> {
    if conversion && root >= 100000 {
        if capture && (-29999..=-27953).contains(&child) {
            return Some((false, 0, 30000 + child, repeat));
        }
        let rank = child.checked_neg()?.checked_sub(100000)?;
        if rank < 0 || (!capture && rank >= root - 100000) {
            return None;
        }
        return Some((true, rank / 2048, rank % 2048, repeat));
    }
    if !(27953..30000).contains(&root) || !(-29999..=-27953).contains(&child) {
        return None;
    }
    let before = 30000 - root;
    let distance = 30000 + child;
    if conversion {
        let reset = capture && remaining <= 2 * before + 4;
        if distance > before && !reset {
            return None;
        }
        return Some((!reset, 0, distance, repeat));
    }
    (distance + 1 == before && distance < child_remaining && !repeat)
        .then_some((true, 0, distance, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversion_uses_winning_children_and_decreasing_distance() {
        assert!(priority(100092, -100091, 97, 96, false, false, true).is_some());
        assert!(priority(100092, -100095, 97, 96, false, false, true).is_none());
        assert!(priority(100092, 40000, 97, 96, false, false, true).is_none());
        assert!(priority(100092, 0, 97, 120, true, false, true).is_none());
        assert!(priority(100092, -29990, 3, 120, true, false, true).is_some());
    }
    #[test]
    fn ordinary_dtm_preserves_the_step_and_rule_clock() {
        assert!(priority(29990, -29991, 20, 19, false, false, false).is_some());
        assert!(priority(29990, -29991, 10, 9, false, false, false).is_none());
        assert!(priority(29990, -29991, 20, 19, false, true, false).is_none());
        assert!(priority(40000, -29991, 20, 19, false, false, false).is_none());
    }
    #[test]
    fn swapped_armies_share_one_material_key() {
        assert_eq!(material_key("KAARNKAAR"), material_key("KAARKAARN"));
        assert_ne!(material_key("KAARNKAAR"), material_key("KAARKAAR"));
    }
}
