use chineseai::xiangqi::{Color, Position, RuleHistoryEntry, RuleOutcome};
use std::{error::Error, fs};

const HEADER: &str = "source\tgame_id\tpieces\tinitial_fen\tattacker\tmoves_before_handoff\treference_d21_cp\tmovetime_ms\tthreads\tengine\tresult\tterminal_reason\tsubsequent_moves";

fn replay(
    position: &mut Position,
    history: &mut Vec<RuleHistoryEntry>,
    moves: &str,
) -> Result<(), String> {
    for text in moves.split_whitespace() {
        if position.rule_outcome_with_history(history).is_some() {
            return Err(format!("终局后仍有着法 {text}"));
        }
        let mv = position
            .parse_uci_move(text)
            .filter(|mv| position.legal_moves_with_rules(history).contains(mv))
            .ok_or_else(|| format!("第 {} 半回合着法 {text} 不合法", history.len()))?;
        history.push(position.rule_history_entry_after_move(mv));
        position.make_move(mv);
    }
    Ok(())
}

fn verify(fields: &[&str]) -> Result<(), String> {
    let [
        _,
        _,
        pieces,
        fen,
        attacker,
        prefix,
        _,
        "120",
        "1",
        _,
        result,
        reason,
        rest,
    ] = fields
    else {
        return Err("列数、限时或线程数不符".into());
    };
    let side = match *attacker {
        "red" => Color::Red,
        "black" => Color::Black,
        _ => return Err(format!("未知执棋方 {attacker}")),
    };
    let mut position = Position::from_fen(fen)?;
    let mut history = position.initial_rule_history();
    replay(&mut position, &mut history, prefix)?;
    let count = (0..90)
        .filter(|&sq| position.piece_at(sq).is_some())
        .count();
    if pieces.parse::<usize>().ok() != Some(count) || position.side_to_move() != side {
        return Err("接手局面的子数或执棋方不符".into());
    }
    if position.rule_outcome_with_history(&history).is_some()
        || position.legal_moves_with_rules(&history).is_empty()
    {
        return Err("接手局面已经结束".into());
    }
    replay(&mut position, &mut history, rest)?;
    let (winner, actual_reason) = match position.rule_outcome_with_history(&history) {
        Some(RuleOutcome::Draw(r)) => (None, format!("{r:?}")),
        Some(RuleOutcome::Win(who)) => (Some(who), "rule".into()),
        None if position.legal_moves_with_rules(&history).is_empty() => (
            Some(position.side_to_move().opposite()),
            "no_legal_moves".into(),
        ),
        None => return Err("棋谱尚未到达终局".into()),
    };
    let actual_result = winner.map_or("D", |who| if who == side { "W" } else { "L" });
    if actual_result != *result || actual_reason != *reason {
        return Err(format!(
            "实际终局为 {actual_result} {actual_reason}，记录为 {result} {reason}"
        ));
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let paths: Vec<_> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        return Err("请提供要复盘的多子残局 TSV 文件".into());
    }
    for path in paths {
        let contents = fs::read_to_string(&path)?;
        let mut lines = contents.lines();
        if lines.next() != Some(HEADER) {
            return Err(format!("{path} 表头不符").into());
        }
        let mut games = 0;
        for line in lines {
            let fields: Vec<_> = line.split('\t').collect();
            verify(&fields).map_err(|error| format!("{path} 第 {} 行，{error}", games + 2))?;
            games += 1;
        }
        println!("{path} 已复盘 {games} 盘");
    }
    Ok(())
}
