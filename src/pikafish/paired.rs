//! 同一正常开局交换红黑，评估自博弈权重的整盘棋力。
use super::{ExternalUci, apply_move_recorded, position_command};
use crate::xiangqi::{Color, Move, Position, RuleOutcome};
use std::{io, path::Path, process::Command};

pub struct Player<'a> {
    pub binary: &'a Path,
    pub weights: &'a Path,
    pub pikafish: bool,
}

impl Player<'_> {
    fn start(&self, empty_dir: &Path) -> io::Result<ExternalUci> {
        let mut command = Command::new(self.binary.canonicalize()?);
        command.current_dir(empty_dir);
        let mut engine = ExternalUci::spawn_command(command)?;
        engine.handshake()?;
        engine.set_option("Threads", "1")?;
        engine.set_option(
            "EvalFile",
            &self.weights.canonicalize()?.display().to_string(),
        )?;
        if self.pikafish {
            engine.set_option("Hash", "64")?;
        } else {
            engine.set_option("FairyEndgame", "false")?;
        }
        engine.write_line("ucinewgame")?;
        engine.wait_ready()?;
        Ok(engine)
    }
}

pub struct FinishedGame {
    pub result: char,
    pub reason: String,
    pub continuation: Vec<String>,
}

pub fn play(
    candidate: &Player<'_>,
    rival: &Player<'_>,
    candidate_color: Color,
    prefix: &[String],
    movetime_ms: u64,
    empty_dir: &Path,
) -> io::Result<FinishedGame> {
    let mut position = Position::startpos();
    let mut history = position.initial_rule_history();
    for text in prefix {
        let mv = Move::from_uci(text)
            .filter(|m| position.legal_moves_with_rules(&history).contains(m))
            .ok_or_else(|| io::Error::other(format!("非法开局着法 {text}")))?;
        if position.rule_outcome_with_history(&history).is_some() {
            return Err(io::Error::other("开局前缀越过终局"));
        }
        apply_move_recorded(&mut position, &mut history, mv);
    }
    let mut left = candidate.start(empty_dir)?;
    let mut right = rival.start(empty_dir)?;
    let mut moves = prefix.to_vec();
    let (winner, reason) = loop {
        match position.rule_outcome_with_history(&history) {
            Some(RuleOutcome::Win(who)) => break (Some(who), "rule".into()),
            Some(RuleOutcome::Draw(reason)) => break (None, format!("{reason:?}")),
            None => {}
        }
        let legal = position.legal_moves_with_rules(&history);
        if legal.is_empty() {
            break (
                Some(position.side_to_move().opposite()),
                "no_legal_moves".into(),
            );
        }
        if moves.len() >= 1600 {
            return Err(io::Error::other("到达 1600 半回合上限，局面尚未终结"));
        }
        let (engine, fish) = if position.side_to_move() == candidate_color {
            (&mut left, candidate.pikafish)
        } else {
            (&mut right, rival.pikafish)
        };
        let mut go = format!("go movetime {movetime_ms}");
        let restricted = legal.len() != position.legal_moves().len();
        if restricted {
            go.push_str(" searchmoves");
            for mv in &legal {
                go.push(' ');
                go.push_str(&mv.to_string());
            }
        }
        if restricted && fish {
            // Pikafish 的重复规则不同。裁判保留真实历史，交给对手的是可选根着法。
            let fen = position.to_fen_with_history(&history);
            let mut fields: Vec<_> = fen.split_whitespace().collect();
            if fields[4].parse::<u16>().map_err(io::Error::other)? >= 120 {
                fields[4] = "119";
            }
            engine.write_line(&format!("position fen {}", fields.join(" ")))?;
        } else {
            engine.write_line(&position_command(None, &moves))?;
        }
        let text = engine.bestmove(&go)?;
        let mv = Move::from_uci(&text)
            .filter(|m| legal.contains(m))
            .ok_or_else(|| {
                io::Error::other(format!(
                    "第 {} 半回合引擎返回非法着法 {text}",
                    moves.len() + 1
                ))
            })?;
        apply_move_recorded(&mut position, &mut history, mv);
        moves.push(text);
    };
    if moves.len() == prefix.len() {
        return Err(io::Error::other("开局已经结束"));
    }
    Ok(FinishedGame {
        result: winner.map_or('D', |who| if who == candidate_color { 'W' } else { 'L' }),
        reason,
        continuation: moves.split_off(prefix.len()),
    })
}
