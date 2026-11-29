mod many_table;
mod fairy_endgame;
use crate::az::{
    AzCandidate, AzMovesLeftParams, AzNnue, AzSearchControl, AzSearchLimits, AzUciSearchResult,
    SplitMix64, cp_from_q, search_uci,
};
use crate::xiangqi::{BOARD_SIZE, Color, Move, Position, RuleHistoryEntry};
use std::io::{self, BufRead, Write};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_UCI_SIMULATIONS: usize = u32::MAX as usize - 1;
// MCTS 会保留整棵搜索树，`go infinite` 必须限制单棵树规模以免 GUI 长时间分析 OOM。
const MAX_UCI_TIME_MS: u64 = 7 * 24 * 60 * 60 * 1_000;
const DEFAULT_SIMULATIONS: usize = 800;
const DEFAULT_CPUCT: f32 = 1.0;
const DEFAULT_CPUCT_AT_ROOT: f32 = 1.9;
const DEFAULT_CPUCT_BASE: f32 = 38_739.0;
const DEFAULT_CPUCT_FACTOR: f32 = 3.894;
const DEFAULT_FPU_VALUE: f32 = 0.23;
const DEFAULT_FPU_VALUE_AT_ROOT: f32 = 1.0;
const DEFAULT_POLICY_SOFTMAX_TEMP: f32 = 1.4;
const DEFAULT_OPENING_TEMPERATURE: f32 = 0.0;
const HUMAN_TIMING_FREE_OPENING_PLIES: usize = 12;
const OPENING_MAX_Q_GAP: f32 = 0.05;
/// 对局/分析时默认开启的连杀证明深度：15 半回合 = 最多 mate in 8。
///
/// 与自博弈配置默认的 9 不同，因为 UCI 这边是"人看着的强度/分析"，而自博弈还要考虑
/// 吞吐。代价实测：根局面没有将军着法时为 0；有将军但无杀时中局 7.31 → 12.52ms
/// （800 sims）；真出杀时一次证明约 31ms（mate-in-8 / 58,178 节点）——那时它直接赢棋。
/// 想省时间可以 `setoption name MateSearchPlies value 0`。
const DEFAULT_MATE_SEARCH_PLIES: usize = 15;
/// 连杀证明的节点预算默认值，与 `AzNnue::mate_search_nodes` 的出厂值保持一致。
///
/// 20 万覆盖实测的 mate-in-8（58,178 节点），同时是"最坏情况花多少时间"的硬兜底。
const DEFAULT_MATE_SEARCH_NODES: usize = 200_000;
const DEFAULT_DEFENSIVE_MATE_SEARCH: bool = true;
const DEFAULT_ENDGAME_DTM_FILE: &str = "data/chessdb-dtm/uci-dtm.sqlite";
const ENDGAME_EVAL_MAX_PIECES: usize = 13;

#[derive(Clone)]
struct UciState {
    fairy: fairy_endgame::Companion,
    fairy_enabled: bool,
    game_id: u64,
    origin_fen: String,
    position: Position,
    rule_history: Vec<RuleHistoryEntry>,
    eval_file: String,
    model: Option<Arc<AzNnue>>,
    endgame_eval_file: String,
    endgame_model: Option<Arc<AzNnue>>,
    simulations: usize,
    threads: usize,
    cpuct: f32,
    cpuct_at_root: f32,
    cpuct_base: f32,
    cpuct_factor: f32,
    cpuct_base_at_root: f32,
    cpuct_factor_at_root: f32,
    fpu_value: f32,
    fpu_value_at_root: f32,
    policy_softmax_temp: f32,
    opening_temp_plies: usize,
    opening_temperature: f32,
    analyse_mode: bool,
    human_move_timing: bool,
    human_time_scale: u64,
    game_ply: Option<usize>,
    draw_score: f32,
    sixty_move_rule: bool,
    repetition_draw: bool,
    rule60_max_ply: u16,
    seed: u64,
    multipv: usize,
    /// 根节点连杀证明的最大半回合数（0 = 关闭）。改动会重置模型，下次 `go` 时按新值加载。
    mate_search_plies: usize,
    /// 根节点连杀证明的节点预算。改动同样会重置模型。
    ///
    /// 这是"用延迟换可证深度"的唯一旋钮：默认 20 万只够证出 mate-in-8（实测 58,178 节点），
    /// 更长的连杀需要更大的预算，代价线性体现在每手耗时上。
    mate_search_nodes: usize,
    defensive_mate_search: bool,
    endgame_dtm_file: String,
    moves_left_params: AzMovesLeftParams,
}

impl Default for UciState {
    fn default() -> Self {
        Self {
            fairy: fairy_endgame::Companion::default(),
            fairy_enabled: true,
            game_id: 0,
            origin_fen: Position::startpos().to_fen(),
            position: Position::startpos(),
            rule_history: Position::startpos().initial_rule_history(),
            eval_file: "model.safetensors".into(),
            model: None,
            endgame_eval_file: String::new(),
            endgame_model: None,
            simulations: DEFAULT_SIMULATIONS,
            threads: 1,
            cpuct: DEFAULT_CPUCT,
            cpuct_at_root: DEFAULT_CPUCT_AT_ROOT,
            cpuct_base: DEFAULT_CPUCT_BASE,
            cpuct_factor: DEFAULT_CPUCT_FACTOR,
            cpuct_base_at_root: DEFAULT_CPUCT_BASE,
            cpuct_factor_at_root: DEFAULT_CPUCT_FACTOR,
            fpu_value: DEFAULT_FPU_VALUE,
            fpu_value_at_root: DEFAULT_FPU_VALUE_AT_ROOT,
            policy_softmax_temp: DEFAULT_POLICY_SOFTMAX_TEMP,
            opening_temp_plies: 0,
            opening_temperature: DEFAULT_OPENING_TEMPERATURE,
            analyse_mode: false,
            human_move_timing: false,
            human_time_scale: 100,
            game_ply: Some(0),
            draw_score: 0.0,
            sixty_move_rule: true,
            repetition_draw: true,
            rule60_max_ply: 120,
            seed: 20260409,
            multipv: 1,
            mate_search_plies: DEFAULT_MATE_SEARCH_PLIES,
            mate_search_nodes: DEFAULT_MATE_SEARCH_NODES,
            defensive_mate_search: DEFAULT_DEFENSIVE_MATE_SEARCH,
            endgame_dtm_file: DEFAULT_ENDGAME_DTM_FILE.into(),
            moves_left_params: AzMovesLeftParams::default(),
        }
    }
}

struct ActiveSearch {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl ActiveSearch {
    fn stop_and_join(self) {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.thread().unpark();
        let _ = self.handle.join();
    }
}

pub fn run_uci() {
    let stdin = io::stdin();
    let mut state = UciState::default();
    let mut active_search: Option<ActiveSearch> = None;
    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if active_search
            .as_ref()
            .is_some_and(|search| search.handle.is_finished())
        {
            let _ = active_search.take().unwrap().handle.join();
        }
        match line.split_whitespace().next() {
            Some("uci") => print_uci_id(),
            Some("isready") => {
                ensure_model(&mut state);
                println!("readyok");
                flush();
            }
            Some("ucinewgame") => {
                stop_active_search(&mut active_search);
                state.position = Position::startpos();
                state.game_id = state.game_id.wrapping_add(1);
                state.origin_fen = state.position.to_fen();
                apply_rule_options(&mut state);
                state.rule_history = state.position.initial_rule_history();
                state.game_ply = Some(0);
                state.seed = 20260409;
            }
            Some("setoption") => {
                stop_active_search(&mut active_search);
                handle_setoption(line, &mut state);
            }
            Some("position") => {
                stop_active_search(&mut active_search);
                handle_position(line, &mut state);
            }
            Some("go") => {
                stop_active_search(&mut active_search);
                active_search = Some(start_go(line, &mut state));
            }
            Some("stop") => stop_active_search(&mut active_search),
            Some("quit") => {
                stop_active_search(&mut active_search);
                break;
            }
            _ => {}
        }
    }
    stop_active_search(&mut active_search);
}

fn stop_active_search(active_search: &mut Option<ActiveSearch>) {
    if let Some(search) = active_search.take() {
        search.stop_and_join();
    }
}

fn print_uci_id() {
    println!("id name ChineseAI AZ-NNUE");
    println!("id author ChineseAI");
    println!("option name EvalFile type string default model.safetensors");
    println!("option name EndgameEvalFile type string default <empty>");
    println!("option name FairyEndgame type check default true");
    println!("option name Simulations type spin default {DEFAULT_SIMULATIONS} min 1 max 100000000");
    println!("option name Threads type spin default 1 min 1 max 1");
    println!("option name MultiPV type spin default 1 min 1 max 64");
    println!("option name Cpuct type string default {DEFAULT_CPUCT}");
    println!("option name CpuctAtRoot type string default {DEFAULT_CPUCT_AT_ROOT}");
    println!("option name CpuctBase type string default {DEFAULT_CPUCT_BASE}");
    println!("option name CpuctFactor type string default {DEFAULT_CPUCT_FACTOR}");
    println!("option name CpuctBaseAtRoot type string default {DEFAULT_CPUCT_BASE}");
    println!("option name CpuctFactorAtRoot type string default {DEFAULT_CPUCT_FACTOR}");
    println!("option name FpuValue type string default {DEFAULT_FPU_VALUE}");
    println!("option name FpuValueAtRoot type string default {DEFAULT_FPU_VALUE_AT_ROOT}");
    println!("option name PolicySoftmaxTemp type string default {DEFAULT_POLICY_SOFTMAX_TEMP}");
    println!("option name OpeningTempPlies type spin default 0 min 0 max 1000");
    println!("option name OpeningTemperature type string default {DEFAULT_OPENING_TEMPERATURE}");
    println!("option name UCI_AnalyseMode type check default false");
    println!("option name HumanMoveTiming type check default false");
    println!("option name HumanTimeScale type spin default 100 min 10 max 500");
    println!("option name DrawScore type string default 0.0");
    println!("option name Sixty Move Rule type check default true");
    println!("option name RepetitionDraw type check default true");
    println!("option name Rule60MaxPly type spin default 120 min 1 max 150");
    println!(
        "option name MateSearchPlies type spin default {DEFAULT_MATE_SEARCH_PLIES} min 0 max 31"
    );
    println!(
        "option name MateSearchNodes type spin default {DEFAULT_MATE_SEARCH_NODES} min 1 max 100000000"
    );
    println!("option name DefensiveMateSearch type check default {DEFAULT_DEFENSIVE_MATE_SEARCH}");
    println!("option name EndgameDtmFile type string default {DEFAULT_ENDGAME_DTM_FILE}");
    let moves_left = AzMovesLeftParams::default();
    println!(
        "option name MovesLeftEnabled type check default {}",
        moves_left.enabled
    );
    println!(
        "option name MovesLeftThreshold type string default {}",
        moves_left.threshold
    );
    println!(
        "option name MovesLeftMaxEffect type string default {}",
        moves_left.max_effect
    );
    println!(
        "option name MovesLeftSlope type string default {}",
        moves_left.slope
    );
    println!(
        "option name MovesLeftConstantFactor type string default {}",
        moves_left.constant_factor
    );
    println!(
        "option name MovesLeftScaledFactor type string default {}",
        moves_left.scaled_factor
    );
    println!(
        "option name MovesLeftQuadraticFactor type string default {}",
        moves_left.quadratic_factor
    );
    println!("uciok");
    flush();
}

fn ensure_model(state: &mut UciState) {
    many_table::init();
    if state.fairy_enabled {
        state.fairy.init();
    }
    if state.model.is_some() {
        return;
    }
    let model = AzNnue::load(&state.eval_file).unwrap_or_else(|err| {
        println!(
            "info string failed to load {}, search disabled: {}",
            state.eval_file, err
        );
        flush();
        std::process::exit(1)
    });
    state.endgame_model = if state.endgame_eval_file.is_empty() {
        None
    } else {
        match AzNnue::load(&state.endgame_eval_file) {
            Ok(endgame) if endgame.arch == model.arch => Some(configure_model(endgame, state)),
            Ok(_) => {
                println!("info string EndgameEvalFile architecture differs from EvalFile");
                None
            }
            Err(err) => {
                println!("info string failed to load EndgameEvalFile: {err}");
                None
            }
        }
    };
    state.model = Some(configure_model(model, state));
}

fn configure_model(mut model: AzNnue, state: &UciState) -> Arc<AzNnue> {
    // 模型和搜索选项一起缓存，避免每手复制整份权重。
    model.moves_left_params = state.moves_left_params;
    model.mate_search_plies = state.mate_search_plies;
    model.mate_search_nodes = state.mate_search_nodes;
    Arc::new(model)
}

fn handle_setoption(line: &str, state: &mut UciState) {
    let tokens = line.split_whitespace().collect::<Vec<_>>();
    let Some(name_index) = tokens.iter().position(|token| *token == "name") else {
        return;
    };
    let value_index = tokens.iter().position(|token| *token == "value");
    let name_end = value_index.unwrap_or(tokens.len());
    let name = tokens[name_index + 1..name_end]
        .join(" ")
        .to_ascii_lowercase();
    let value = value_index
        .map(|index| tokens[index + 1..].join(" "))
        .unwrap_or_default();

    match name.as_str() {
        "movesleftenabled" => {
            if let Ok(enabled) = value.to_ascii_lowercase().parse::<bool>() {
                state.moves_left_params.enabled = enabled;
                state.model = None;
            }
        }
        "movesleftthreshold"
        | "movesleftmaxeffect"
        | "movesleftslope"
        | "movesleftconstantfactor"
        | "movesleftscaledfactor"
        | "movesleftquadraticfactor" => {
            if let Ok(number) = value.parse::<f32>()
                && number.is_finite()
            {
                let field = match name.as_str() {
                    "movesleftthreshold" => &mut state.moves_left_params.threshold,
                    "movesleftmaxeffect" => &mut state.moves_left_params.max_effect,
                    "movesleftslope" => &mut state.moves_left_params.slope,
                    "movesleftconstantfactor" => &mut state.moves_left_params.constant_factor,
                    "movesleftscaledfactor" => &mut state.moves_left_params.scaled_factor,
                    _ => &mut state.moves_left_params.quadratic_factor,
                };
                *field = number;
                state.moves_left_params = state.moves_left_params.normalize();
                state.model = None;
            }
        }

        "multipv" => {
            if let Ok(value) = value.parse::<usize>() {
                state.multipv = value.clamp(1, 64);
            }
        }
        "evalfile" => {
            state.eval_file = value;
            state.model = None;
        }
        "endgameevalfile" => {
            state.endgame_eval_file = if value == "<empty>" {
                String::new()
            } else {
                value
            };
            state.model = None;
        }
        // 连杀预算是模型上的搜索参数，所以这里跟 `evalfile` 一样重置模型（懒加载）：
        // 下次 `go` 时按新值设好，搜索过程中就不需要为每一手克隆整份模型。
        "matesearchplies" => {
            state.mate_search_plies = value
                .parse::<usize>()
                .unwrap_or(state.mate_search_plies)
                .min(31);
            state.model = None;
        }
        // 连杀证明的节点预算：唯一的"用延迟换深度"旋钮。
        // 默认 20 万只够 mate-in-8；想证更长的杀就调大（代价线性体现在每手耗时上）。
        "matesearchnodes" => {
            state.mate_search_nodes = value
                .parse::<usize>()
                .unwrap_or(state.mate_search_nodes)
                .max(1);
            state.model = None;
        }
        "defensivematesearch" => state.defensive_mate_search = value.eq_ignore_ascii_case("true"),
        "endgamedtmfile" => state.endgame_dtm_file = value,
        "simulations" => {
            state.simulations = value.parse::<usize>().unwrap_or(state.simulations).max(1);
        }
        "threads" => {
            let _ = value;
            state.threads = 1;
        }
        "cpuct" => {
            state.cpuct = value.parse::<f32>().unwrap_or(state.cpuct).max(0.0);
        }
        "cpuctatroot" => {
            state.cpuct_at_root = value.parse::<f32>().unwrap_or(state.cpuct_at_root).max(0.0);
        }
        "cpuctbase" => {
            state.cpuct_base = value.parse::<f32>().unwrap_or(state.cpuct_base).max(1.0);
        }
        "cpuctfactor" => {
            state.cpuct_factor = value.parse::<f32>().unwrap_or(state.cpuct_factor).max(0.0);
        }
        "cpuctbaseatroot" => {
            state.cpuct_base_at_root = value
                .parse::<f32>()
                .unwrap_or(state.cpuct_base_at_root)
                .max(1.0);
        }
        "cpuctfactoratroot" => {
            state.cpuct_factor_at_root = value
                .parse::<f32>()
                .unwrap_or(state.cpuct_factor_at_root)
                .max(0.0);
        }
        "fpuvalue" => {
            state.fpu_value = value.parse::<f32>().unwrap_or(state.fpu_value).max(0.0);
        }
        "fpuvalueatroot" => {
            state.fpu_value_at_root = value
                .parse::<f32>()
                .unwrap_or(state.fpu_value_at_root)
                .max(0.0);
        }
        "policysoftmaxtemp" => {
            state.policy_softmax_temp = value
                .parse::<f32>()
                .unwrap_or(state.policy_softmax_temp)
                .max(1.0e-3);
        }
        "openingtempplies" => {
            state.opening_temp_plies = value
                .parse::<usize>()
                .unwrap_or(state.opening_temp_plies)
                .min(1000);
        }
        "openingtemperature" => {
            if let Ok(temperature) = value.parse::<f32>()
                && temperature.is_finite()
            {
                state.opening_temperature = temperature.clamp(0.0, 2.0);
            }
        }
        "fairyendgame" => state.fairy_enabled = value.eq_ignore_ascii_case("true"),
        "uci_analysemode" => state.analyse_mode = value.eq_ignore_ascii_case("true"),
        "humanmovetiming" => state.human_move_timing = value.eq_ignore_ascii_case("true"),
        "humantimescale" => {
            if let Ok(scale) = value.parse::<u64>() {
                state.human_time_scale = scale.clamp(10, 500);
            }
        }
        "drawscore" => {
            state.draw_score = value
                .parse::<f32>()
                .unwrap_or(state.draw_score)
                .clamp(-1.0, 1.0);
        }
        "sixty move rule" => {
            state.sixty_move_rule = value.eq_ignore_ascii_case("true");
            apply_rule_options(state);
        }
        "repetitiondraw" => {
            state.repetition_draw = value.eq_ignore_ascii_case("true");
            apply_rule_options(state);
        }
        "rule60maxply" => {
            state.rule60_max_ply = value
                .parse::<u16>()
                .unwrap_or(state.rule60_max_ply)
                .clamp(1, 150);
            apply_rule_options(state);
        }
        _ => {}
    }
}

fn apply_rule_options(state: &mut UciState) {
    state.position.set_repetition_draw_enabled(state.repetition_draw);
    state
        .position
        .set_rule60_max_ply(state.sixty_move_rule.then_some(state.rule60_max_ply));
}

fn handle_position(line: &str, state: &mut UciState) {
    let tokens = line.split_whitespace().collect::<Vec<_>>();
    let moves_index = tokens.iter().position(|token| *token == "moves");
    let (mut position, base_ply) = match tokens.get(1) {
        Some(&"startpos") => (Position::startpos(), Some(0)),
        Some(&"fen") => {
            let fen = tokens[2..moves_index.unwrap_or(tokens.len())].join(" ");
            let Ok(position) = Position::from_fen(&fen) else {
                println!("info string invalid position FEN");
                return;
            };
            let base_ply = fen_game_ply(&fen, position.side_to_move());
            (position, base_ply)
        }
        _ => return,
    };
    position.set_rule60_max_ply(state.sixty_move_rule.then_some(state.rule60_max_ply));
    position.set_repetition_draw_enabled(state.repetition_draw);
    let origin_fen = position.to_fen();
    let mut history = position.initial_rule_history();
    if let Some(index) = moves_index {
        if let Err(error) = apply_uci_moves(&mut position, &mut history, &tokens[index + 1..]) {
            println!("info string {error}; position rejected");
            return;
        }
    }
    state.game_ply = base_ply.map(|ply| ply.saturating_add(history.len() - 1));
    state.origin_fen = origin_fen;
    state.position = position;
    state.rule_history = history;
}

fn fen_game_ply(fen: &str, side: Color) -> Option<usize> {
    let fullmove = fen.split_whitespace().nth(5)?.parse::<usize>().ok()?;
    Some(
        fullmove
            .checked_sub(1)?
            .saturating_mul(2)
            .saturating_add(usize::from(side == Color::Black)),
    )
}

fn apply_uci_moves(
    position: &mut Position,
    rule_history: &mut Vec<RuleHistoryEntry>,
    moves: &[&str],
) -> Result<(), String> {
    for (ply, text) in moves.iter().enumerate() {
        let mv = position
            .parse_uci_move(text)
            .ok_or_else(|| format!("invalid history move {} at ply {}", text, ply + 1))?;
        // `position ... moves` is the external controller's authoritative game
        // history. Accept every board-legal move even if its tournament rule set
        // differs from ours; our repetition rules only guide future search moves.
        if !position.legal_moves().contains(&mv) {
            return Err(format!("illegal history move {} at ply {}", text, ply + 1));
        }
        rule_history.push(position.rule_history_entry_after_move(mv));
        position.make_move(mv);
    }
    Ok(())
}

fn uci_root_moves(position: &Position, rule_history: &[RuleHistoryEntry]) -> Vec<Move> {
    let filtered = position.legal_moves_with_rules(rule_history);
    if filtered.is_empty() {
        position.legal_moves()
    } else {
        filtered
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct GoParams {
    searchmoves: Vec<String>,
    wtime_ms: Option<u64>,
    btime_ms: Option<u64>,
    winc_ms: u64,
    binc_ms: u64,
    moves_to_go: Option<u64>,
    move_time_ms: Option<u64>,
    nodes: Option<usize>,
    depth: Option<usize>,
    /// `go mate N`：证明 N 手以内的连杀。此前这个 token 只出现在 `is_go_keyword` 里，
    /// 命令会被静默忽略并退化成普通 MCTS。
    mate: Option<usize>,
    infinite: bool,
}

fn parse_go(line: &str) -> GoParams {
    let tokens = line.split_whitespace().collect::<Vec<_>>();
    let mut params = GoParams::default();
    let mut index = 1usize;
    while index < tokens.len() {
        let token = tokens[index];
        match token {
            "searchmoves" => {
                index += 1;
                while index < tokens.len() && !is_go_keyword(tokens[index]) {
                    params.searchmoves.push(tokens[index].to_owned());
                    index += 1;
                }
                continue;
            }
            "wtime" => params.wtime_ms = parse_next(&tokens, index),
            "btime" => params.btime_ms = parse_next(&tokens, index),
            "winc" => params.winc_ms = parse_next(&tokens, index).unwrap_or(0),
            "binc" => params.binc_ms = parse_next(&tokens, index).unwrap_or(0),
            "movestogo" => params.moves_to_go = parse_next(&tokens, index),
            "movetime" => params.move_time_ms = parse_next(&tokens, index),
            "nodes" => params.nodes = parse_next(&tokens, index),
            "depth" => params.depth = parse_next(&tokens, index),
            "mate" => params.mate = parse_next(&tokens, index),
            "infinite" => {
                params.infinite = true;
                index += 1;
                continue;
            }
            _ => {
                index += 1;
                continue;
            }
        }
        index += 2;
    }
    params
}

fn parse_next<T: std::str::FromStr>(tokens: &[&str], index: usize) -> Option<T> {
    tokens.get(index + 1)?.parse().ok()
}

fn is_go_keyword(token: &str) -> bool {
    matches!(
        token,
        "searchmoves"
            | "ponder"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "depth"
            | "nodes"
            | "mate"
            | "movetime"
            | "infinite"
    )
}

fn time_budget_ms(params: &GoParams, side: Color) -> Option<u64> {
    if let Some(move_time_ms) = params.move_time_ms {
        return Some(move_time_ms.clamp(1, MAX_UCI_TIME_MS));
    }
    if params.infinite {
        return None;
    }
    let (remaining_ms, increment_ms) = match side {
        Color::Red => (params.wtime_ms?, params.winc_ms),
        Color::Black => (params.btime_ms?, params.binc_ms),
    };
    let usable_ms = remaining_ms.max(1);
    let moves = params.moves_to_go.unwrap_or(24).max(1);
    let target_ms = usable_ms / moves + increment_ms.saturating_mul(3) / 4;
    let maximum_ms = (usable_ms / 5).max(1);
    Some(target_ms.clamp(1, maximum_ms).min(MAX_UCI_TIME_MS))
}

fn start_go(line: &str, state: &mut UciState) -> ActiveSearch {
    ensure_model(state);
    let params = parse_go(line);
    let snapshot = state.clone();
    state.seed = state.seed.wrapping_add(1);
    let stop = Arc::new(AtomicBool::new(false));
    let search_stop = Arc::clone(&stop);
    let handle = thread::spawn(move || run_go_search(snapshot, params, search_stop));
    ActiveSearch { stop, handle }
}

/// `go mate N` → 连杀证明的最大半回合数。N 手杀 = 2N-1 半回合；N=0（UCI 里表示"不限"）
/// 取 31 半回合 = mate in 16。
fn mate_search_plies_for(moves: usize) -> usize {
    if moves == 0 {
        31
    } else {
        moves.saturating_mul(2).saturating_sub(1)
    }
}

/// 本次搜索实际使用的连杀深度：`go mate N` 优先，否则用 UCI 选项 `MateSearchPlies`。
fn resolved_mate_plies(option: usize, params: &GoParams) -> usize {
    params.mate.map_or(option.min(31), mate_search_plies_for)
}

fn run_go_search(state: UciState, params: GoParams, stop: Arc<AtomicBool>) {
    let loaded = state
        .endgame_model
        .as_ref()
        .filter(|_| {
            (0..BOARD_SIZE)
                .filter(|&square| state.position.piece_at(square).is_some())
                .count()
                <= ENDGAME_EVAL_MAX_PIECES
        })
        .or(state.model.as_ref())
        .expect("model was loaded");
    // 连杀深度：`go mate N` 临时覆盖 UCI 选项 `MateSearchPlies`。
    // 选项的值在 `ensure_model` 里已经写进模型，所以普通 `go` 走"相等"分支、**不克隆**；
    // 只有 `go mate N` 与模型当前值不同时才克隆一份给本次搜索用。
    let mate_plies = resolved_mate_plies(state.mate_search_plies, &params);
    let patched;
    let model: &AzNnue = if mate_plies == loaded.mate_search_plies {
        loaded
    } else {
        patched = {
            let mut patched = (**loaded).clone();
            patched.mate_search_plies = mate_plies;
            patched
        };
        &patched
    };

    let mut legal = uci_root_moves(&state.position, &state.rule_history);
    let root_has_legal_moves = !legal.is_empty();
    if !params.searchmoves.is_empty() {
        legal.retain(|mv| {
            params
                .searchmoves
                .iter()
                .any(|text| state.position.parse_uci_move(text) == Some(*mv))
        });
    }

    if legal.is_empty() {
        let score = if root_has_legal_moves {
            "cp 0"
        } else {
            "cp -1000"
        };
        println!("info depth 1 nodes 0 time 0 score {score}");
        println!("bestmove 0000");
        flush();
        return;
    }

    let budget_ms = time_budget_ms(&params, state.position.side_to_move());
    let has_time_control = budget_ms.is_some() || params.infinite;
    let simulations = uci_simulation_limit(&params, state.simulations, has_time_control);
    let started = Instant::now();
    let deadline = budget_ms.map(|budget| started + Duration::from_millis(budget));
    let control = AzSearchControl::new(Arc::clone(&stop), deadline);
    if !state.endgame_dtm_file.is_empty()
        && state.multipv == 1
        && !state.analyse_mode
        && !state.human_move_timing
        && !params.infinite
        && params.mate.is_none()
        && !stop.load(Ordering::Relaxed)
        && let Some((mv, distance)) = crate::az::local_dtm_win(
            std::path::Path::new(&state.endgame_dtm_file),
            &state.position,
            &state.rule_history,
            &legal,
        )
        && !stop.load(Ordering::Relaxed)
        && deadline.is_none_or(|end| Instant::now() < end)
    {
        println!("info string endgame-dtm plies={distance}");
        println!(
            "info depth 1 nodes 0 time {} score mate {} pv {mv}",
            started.elapsed().as_millis(),
            distance.div_ceil(2)
        );
        println!("bestmove {mv}");
        flush();
        return;
    }
    if budget_ms.is_some_and(|ms| ms >= 40)
        && params.mate.is_none()
        && !params.infinite
        && state.multipv == 1
        && !state.analyse_mode
        && !state.human_move_timing
        && !stop.load(Ordering::Relaxed)
        && let Some(end) = deadline
        && let Some(mv) = many_table::choose(&state.position, &state.rule_history, &legal, end)
        && Instant::now() < end
        && !stop.load(Ordering::Relaxed)
    {
        println!("info string endgame-table");
        println!(
            "info depth 1 nodes 0 time {} pv {mv}",
            started.elapsed().as_millis()
        );
        println!("bestmove {mv}");
        flush();
        return;
    }
    if state.fairy_enabled
        && budget_ms.is_some_and(|ms| (90..=150).contains(&ms))
        && params.depth.is_none()
        && params.nodes.is_none()
        && params.mate.is_none()
        && !params.infinite
        && state.multipv == 1
        && !state.analyse_mode
        && !state.human_move_timing
        && state.sixty_move_rule
        && state.rule60_max_ply == 120
        && state.repetition_draw
        && state.draw_score == 0.0
        && (8..=16).contains(&state.position.occupied_squares().count())
        && !stop.load(Ordering::Relaxed)
        && let Some(end) = deadline
        && let Some(mv) = state.fairy.choose(
            &state.origin_fen,
            &state.rule_history,
            &legal,
            state.game_id,
            end,
            &stop,
        )
        && Instant::now() < end
        && !stop.load(Ordering::Relaxed)
    {
        println!("info string endgame-fairy 14.0.1-xq");
        println!("info time {} pv {mv}", started.elapsed().as_millis());
        println!("bestmove {mv}");
        flush();
        return;
    }
    println!(
        "info string searchparams cpuct={:.4}/{:.4} base={:.1}/{:.1} factor={:.4}/{:.4} fpu={:.4}/{:.4} policytemp={:.4}",
        state.cpuct,
        state.cpuct_at_root,
        state.cpuct_base,
        state.cpuct_base_at_root,
        state.cpuct_factor,
        state.cpuct_factor_at_root,
        state.fpu_value,
        state.fpu_value_at_root,
        state.policy_softmax_temp
    );
    flush();
    let mut last_score_source = None;
    // 已经打印过的节点数：用来判断"最后一次 info 是否已经报过"，避免重复行。
    // 连杀证明/规则终局会在第一轮模拟之前就让循环 break，此时它仍是 None。
    let mut last_reported_nodes = None;
    let mut report_progress = |progress: &AzUciSearchResult| {
        if let Some(proven) = high_score_source(progress) {
            if last_score_source != Some(proven) {
                print_high_score_source(progress, proven);
                last_score_source = Some(proven);
            }
        }
        print_search_info(progress, started);
        last_reported_nodes = Some(progress.search.simulations);
        flush();
    };
    // 只在多子残局的限时搜索线程内跳过历史位板的空格。
    crate::az::set_sparse_history_for_uci(
        budget_ms.is_some() && (8..=16).contains(&state.position.occupied_squares().count()),
    );
    let report = search_uci(
        &state.position,
        state.rule_history.clone(),
        legal,
        model,
        AzSearchLimits {
            simulations,
            seed: state.seed,
            cpuct: state.cpuct,
            cpuct_at_root: state.cpuct_at_root,
            cpuct_base: state.cpuct_base,
            cpuct_factor: state.cpuct_factor,
            cpuct_base_at_root: state.cpuct_base_at_root,
            cpuct_factor_at_root: state.cpuct_factor_at_root,
            max_depth: params.depth.unwrap_or(0),
            root_dirichlet_alpha: 0.0,
            root_exploration_fraction: 0.0,
            fpu_value: state.fpu_value,
            fpu_value_at_root: state.fpu_value_at_root,
            fpu_absolute_at_root: true,
            minimum_kldgain_per_node: 0.0,
            policy_softmax_temp: state.policy_softmax_temp,
            draw_score: state.draw_score,
            value_scale: 1.0,
        },
        &control,
        state.defensive_mate_search && params.mate.is_none(),
        state.multipv,
        &mut report_progress,
    );
    let result = &report.search;
    if let Some(proven) = high_score_source(&report) {
        if last_score_source != Some(proven) {
            print_high_score_source(&report, proven);
        }
    }
    print_mate_diagnostic(&report);
    for (mv, proof) in &report.defensive_mates {
        println!(
            "info string defense refuted={mv} reply={} plies={} nodes={}",
            proof.mv, proof.plies, proof.nodes
        );
    }
    // 搜索可能在第一轮模拟之前就已经被"证明"了（连杀证明、规则终局、唯一合法着法……），
    // 那样 `search_uci` 的循环一进去就 break，而进度回调是每 64 次模拟才触发一次 ——
    // 结果一条 `info` 都不打印，紧接着的无限分析等待会让引擎在 GUI 里彻底静默。
    // 所以这里**兜底补一条**最终 info：无论搜索是怎么结束的，GUI 总能看到结果。
    if last_reported_nodes != Some(result.simulations) {
        print_search_info(&report, started);
        flush();
    }
    // 无限分析在收到 stop 前不发 bestmove；证明终局后等待。
    while params.infinite && !stop.load(Ordering::Relaxed) {
        thread::park_timeout(Duration::from_millis(10));
    }
    match result.best_move {
        Some(mv) => {
            let temperature = opening_temperature_for(&state, &params);
            let chosen = if temperature > 0.0 {
                let entropy = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |time| time.as_nanos() as u64);
                choose_opening_move(&result.candidates, mv, temperature, state.seed ^ entropy)
            } else {
                mv
            };
            print_search_info(&report, started);
            if chosen != mv {
                println!(
                    "info string openingtemp ply={} temperature={:.2} searchbest={} sampled={}",
                    state.game_ply.unwrap_or(0),
                    state.opening_temperature,
                    mv,
                    chosen
                );
            }
            if state.human_move_timing
                && state.game_ply.is_none_or(|ply| ply >= HUMAN_TIMING_FREE_OPENING_PLIES)
                && !state.analyse_mode
                && !params.infinite
                && params.mate.is_none()
                && !stop.load(Ordering::Relaxed)
            {
                let priors: Vec<_> = result
                    .candidates
                    .iter()
                    .map(|candidate| candidate.raw_prior)
                    .collect();
                let target = Instant::now() + human_move_delay(&priors, state.human_time_scale);
                flush();
                while !stop.load(Ordering::Relaxed) {
                    let Some(remaining) = target.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    thread::park_timeout(remaining);
                }
            }
            println!("bestmove {chosen}");
        }
        None => {
            println!(
                "info depth 1 nodes {} time {} score cp {}",
                result.simulations,
                started.elapsed().as_millis(),
                result.value_cp
            );
            println!("bestmove 0000");
        }
    }
    flush();
}

fn human_move_delay(priors: &[f32], scale_percent: u64) -> Duration {
    if priors.len() < 2 {
        return Duration::ZERO;
    }
    let top_prior = priors.iter().copied().fold(0.0_f32, f32::max);
    if top_prior >= 0.80 {
        return Duration::ZERO;
    }
    let entropy = priors
        .iter()
        .copied()
        .filter(|&p| p > 0.0)
        .map(|p| -p * p.ln())
        .sum::<f32>()
        / (priors.len() as f32).ln();
    // 首选从 60% 到 80% 时逐步去掉等待，避免在阈值附近突然跳变。
    let confidence_taper = ((0.80 - top_prior) / 0.20).clamp(0.0, 1.0);
    let delay_ms = (50.0 * scale_percent as f32 * entropy.clamp(0.0, 1.0).powi(2)
        * confidence_taper)
        .round() as u64;
    Duration::from_millis(delay_ms)
}

fn uci_simulation_limit(params: &GoParams, configured: usize, has_time_control: bool) -> usize {
    let requested = params.nodes.unwrap_or(if params.infinite {
        MAX_UCI_SIMULATIONS
    } else if has_time_control {
        MAX_UCI_SIMULATIONS
    } else {
        configured.max(1)
    });
    requested.clamp(1, MAX_UCI_SIMULATIONS)
}

fn high_score_source(report: &AzUciSearchResult) -> Option<bool> {
    report
        .variations
        .first()
        .filter(|pv| cp_from_q(pv.q).abs() >= 900)
        .map(|pv| pv.proven.is_some())
}

fn print_high_score_source(report: &AzUciSearchResult, proven: bool) {
    println!(
        "info string high score q={:.3} source={}",
        report.variations[0].q,
        if proven {
            "search-proof"
        } else {
            "value-estimate"
        }
    );
}

/// 根节点连杀证明的诊断。
///
/// 三种结果都打印，且只在最终结果时打印一次：
/// - `source=search-proof`：证出连杀（含手数、半回合数、耗时节点数）；
/// - `source=no-mate`：在给定深度内确实没有连杀；
/// - `source=node-budget`：预算撞墙，**没找到不代表没有**——调大 `MateSearchNodes` 再看。
///
/// 此前这三种情况在 GUI 里完全无法区分（都只是"什么都没发生"）。
fn print_mate_diagnostic(report: &AzUciSearchResult) {
    if let Some(mate) = report.search.mate_search {
        println!("info string {}", mate.uci_diagnostic());
    }
}

fn print_search_info(report: &AzUciSearchResult, started: Instant) {
    let result = &report.search;
    let elapsed_ms = started.elapsed().as_millis();
    let nps = result.simulations as u128 * 1000 / elapsed_ms.max(1);
    for (index, pv) in report.variations.iter().enumerate() {
        let wdl = uci_wdl(pv.wdl);
        let moves = pv
            .moves
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "info depth {} seldepth {} multipv {} nodes {} nps {} time {} score cp {} wdl {} {} {} pv {}",
            result.search_depth_avg.round() as usize,
            result.search_depth_max,
            index + 1,
            result.simulations,
            nps,
            elapsed_ms,
            cp_from_q(pv.q),
            wdl[0],
            wdl[1],
            wdl[2],
            moves,
        );
    }
    if report.variations.is_empty() {
        println!(
            "info depth 0 nodes {} time {} score cp {}",
            result.simulations, elapsed_ms, result.value_cp
        );
    }
}

fn uci_wdl(probabilities: [f32; 3]) -> [u16; 3] {
    let mut wdl = probabilities.map(|value| (value.clamp(0.0, 1.0) * 1000.0).round() as u16);
    let sum = wdl.iter().copied().map(i32::from).sum::<i32>();
    let draw = (i32::from(wdl[1]) + 1000 - sum).clamp(0, 1000) as u16;
    wdl[1] = draw;
    wdl
}

fn flush() {
    let _ = io::stdout().flush();
}

fn opening_temperature_for(state: &UciState, params: &GoParams) -> f32 {
    if state.analyse_mode || params.infinite || params.mate.is_some() {
        return 0.0;
    }
    if state
        .game_ply
        .is_some_and(|ply| ply < state.opening_temp_plies)
    {
        state.opening_temperature
    } else {
        0.0
    }
}

fn choose_opening_move(
    candidates: &[AzCandidate],
    best: Move,
    temperature: f32,
    seed: u64,
) -> Move {
    let priority = candidates
        .iter()
        .map(AzCandidate::proof_priority)
        .max()
        .unwrap_or(0);
    // 最高优先级为胜或负时，根节点已有明确胜负证明。
    if priority != 1 || temperature <= 0.0 {
        return best;
    }
    let Some(best_q) = candidates
        .iter()
        .find(|candidate| candidate.mv == best)
        .map(|candidate| candidate.q)
        .filter(|q| q.is_finite())
    else {
        return best;
    };
    let eligible = |candidate: &AzCandidate| {
        candidate.proof_priority() == priority
            && candidate.q.is_finite()
            && best_q - candidate.q <= OPENING_MAX_Q_GAP
    };
    let max_visits = candidates
        .iter()
        .filter(|candidate| eligible(candidate))
        .map(|candidate| candidate.visits)
        .max()
        .unwrap_or(0);
    if max_visits == 0 {
        return best;
    }
    let exponent = 1.0 / temperature;
    let weight = |candidate: &AzCandidate| {
        if !eligible(candidate) {
            return 0.0;
        }
        let visit_ratio = candidate.visits as f32 / max_visits as f32;
        if visit_ratio < 0.25 {
            0.0
        } else {
            visit_ratio.powf(exponent)
        }
    };
    let total = candidates.iter().map(&weight).sum::<f32>();
    let mut rng = SplitMix64::new(seed);
    let mut ticket = rng.unit_f32() * total;
    for candidate in candidates {
        let candidate_weight = weight(candidate);
        if ticket < candidate_weight {
            return candidate.mv;
        }
        ticket -= candidate_weight;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_defaults_use_the_single_uci_default_source() {
        let state = UciState::default();
        assert_eq!(state.simulations, DEFAULT_SIMULATIONS);
        assert_eq!(state.cpuct, DEFAULT_CPUCT);
        assert_eq!(state.cpuct_at_root, DEFAULT_CPUCT_AT_ROOT);
        assert_eq!(state.cpuct_base, DEFAULT_CPUCT_BASE);
        assert_eq!(state.cpuct_factor, DEFAULT_CPUCT_FACTOR);
        assert_eq!(state.cpuct_base_at_root, DEFAULT_CPUCT_BASE);
        assert_eq!(state.cpuct_factor_at_root, DEFAULT_CPUCT_FACTOR);
        assert_eq!(state.fpu_value, DEFAULT_FPU_VALUE);
        assert_eq!(state.fpu_value_at_root, DEFAULT_FPU_VALUE_AT_ROOT);
        assert_eq!(state.policy_softmax_temp, DEFAULT_POLICY_SOFTMAX_TEMP);
        assert_eq!(state.opening_temp_plies, 0);
        assert_eq!(state.opening_temperature, DEFAULT_OPENING_TEMPERATURE);
        assert_eq!(state.game_ply, Some(0));
    }

    #[test]
    fn parses_standard_go_time_and_search_limits() {
        let params = parse_go(
            "go searchmoves a0a1 b0b1 wtime 60000 btime 50000 winc 1000 binc 500 \
             movestogo 20 nodes 1234 depth 12",
        );

        assert_eq!(params.searchmoves, ["a0a1", "b0b1"]);
        assert_eq!(params.wtime_ms, Some(60_000));
        assert_eq!(params.btime_ms, Some(50_000));
        assert_eq!(params.winc_ms, 1_000);
        assert_eq!(params.binc_ms, 500);
        assert_eq!(params.moves_to_go, Some(20));
        assert_eq!(params.nodes, Some(1_234));
        assert_eq!(params.depth, Some(12));
    }

    /// `go mate N` 以前只出现在 `is_go_keyword` 里，命令会被静默忽略并退化成普通 MCTS。
    #[test]
    fn go_mate_is_parsed_and_mapped_to_a_ply_budget() {
        assert_eq!(parse_go("go mate 8").mate, Some(8));
        assert_eq!(parse_go("go depth 12").mate, None);
        assert_eq!(parse_go("go infinite").mate, None);
        // 与 searchmoves 这类多 token 指令混用时也要能解析出来。
        assert_eq!(
            parse_go("go searchmoves a0a1 b0c2 mate 3").mate,
            Some(3),
            "mate 必须能被 is_go_keyword 正确截断"
        );
        assert_eq!(mate_search_plies_for(1), 1);
        assert_eq!(mate_search_plies_for(5), 9);
        assert_eq!(mate_search_plies_for(8), 15);
        assert_eq!(mate_search_plies_for(0), 31);
    }

    /// 对局中必须**默认**就开连杀证明（UCI 选项 `MateSearchPlies`），否则普通 `go`
    /// 会退化成纯 MCTS、在 mate-in-8 那类局面上找不到杀；`go mate N` 只做临时覆盖。
    #[test]
    fn mate_search_default_is_on_and_option_round_trips() {
        let mut state = UciState::default();
        assert_eq!(state.mate_search_plies, 15, "UCI 默认应是 mate in 8");
        assert_eq!(
            resolved_mate_plies(state.mate_search_plies, &parse_go("go movetime 1000")),
            15,
            "普通 go 用选项值"
        );
        assert_eq!(
            resolved_mate_plies(state.mate_search_plies, &parse_go("go infinite")),
            15
        );
        assert_eq!(
            resolved_mate_plies(state.mate_search_plies, &parse_go("go mate 5")),
            9,
            "go mate N 临时覆盖"
        );

        handle_setoption("setoption name MateSearchPlies value 0", &mut state);
        assert_eq!(state.mate_search_plies, 0, "可以关掉");
        assert!(state.model.is_none(), "改动要重置模型以便下次按新值加载");
        assert_eq!(
            resolved_mate_plies(state.mate_search_plies, &parse_go("go movetime 1000")),
            0
        );
        handle_setoption("setoption name MateSearchPlies value 99", &mut state);
        assert_eq!(state.mate_search_plies, 31, "上限 clamp 到 31");
    }

    /// `MateSearchNodes` 是"用延迟换可证深度"的旋钮：必须能设置、必须有下限、改了要重置模型。
    #[test]
    fn moves_left_options_apply_and_reject_non_finite_values() {
        let mut state = UciState::default();
        assert_eq!(state.moves_left_params, AzMovesLeftParams::default());
        for (name, value) in [
            ("MovesLeftThreshold", "0.9"),
            ("MovesLeftMaxEffect", "0.02"),
            ("MovesLeftSlope", "0.001"),
            ("MovesLeftConstantFactor", "0.1"),
            ("MovesLeftScaledFactor", "1.2"),
            ("MovesLeftQuadraticFactor", "-0.4"),
        ] {
            state.model = Some(Arc::new(AzNnue::random(8, 83)));
            handle_setoption(&format!("setoption name {name} value {value}"), &mut state);
            assert!(
                state.model.is_none(),
                "{name} must update the next loaded model"
            );
        }
        assert_eq!(
            state.moves_left_params,
            AzMovesLeftParams {
                enabled: true,
                threshold: 0.9,
                max_effect: 0.02,
                slope: 0.001,
                constant_factor: 0.1,
                scaled_factor: 1.2,
                quadratic_factor: -0.4,
            }
        );
        for invalid in ["NaN", "inf", "bad"] {
            handle_setoption(
                &format!("setoption name MovesLeftThreshold value {invalid}"),
                &mut state,
            );
            assert_eq!(state.moves_left_params.threshold, 0.9);
        }
        handle_setoption("setoption name MovesLeftEnabled value false", &mut state);
        assert!(!state.moves_left_params.enabled);
        handle_setoption("setoption name MovesLeftThreshold value 5", &mut state);
        assert_eq!(state.moves_left_params.threshold, 1.0);
        handle_setoption("setoption name MovesLeftMaxEffect value -1", &mut state);
        assert_eq!(state.moves_left_params.max_effect, 0.0);
    }

    #[test]
    fn mate_search_nodes_option_round_trips() {
        let mut state = UciState::default();
        assert_eq!(state.mate_search_nodes, 200_000, "默认覆盖实测的 mate-in-8");

        handle_setoption("setoption name MateSearchNodes value 2000000", &mut state);
        assert_eq!(state.mate_search_nodes, 2_000_000);
        assert!(state.model.is_none(), "改动要重置模型以便下次按新值加载");

        handle_setoption("setoption name MateSearchNodes value 0", &mut state);
        assert_eq!(state.mate_search_nodes, 1, "0 属于无效值，clamp 到 1");

        // 解析失败必须保留**当前**值，而不是回落到出厂默认。
        handle_setoption("setoption name MateSearchNodes value 500000", &mut state);
        handle_setoption("setoption name MateSearchNodes value garbage", &mut state);
        assert_eq!(state.mate_search_nodes, 500_000, "解析失败保留原值");
    }

    #[test]
    fn movetime_uses_exact_budget_and_clock_budget_is_bounded() {
        let move_time = parse_go("go movetime 1000");
        assert_eq!(time_budget_ms(&move_time, Color::Red), Some(1_000));

        let clock = parse_go("go wtime 60000 btime 30000 winc 1000 binc 0 movestogo 20");
        assert_eq!(time_budget_ms(&clock, Color::Red), Some(3_750));
        assert_eq!(time_budget_ms(&clock, Color::Black), Some(1_500));

        let infinite = parse_go("go infinite");
        assert_eq!(time_budget_ms(&infinite, Color::Red), None);
    }

    #[test]
    fn infinite_analysis_runs_until_stop_or_explicit_nodes() {
        let infinite = parse_go("go infinite");
        assert_eq!(
            uci_simulation_limit(&infinite, 10_000, true),
            MAX_UCI_SIMULATIONS
        );

        let explicit = parse_go("go infinite nodes 100000000");
        assert_eq!(uci_simulation_limit(&explicit, 10_000, true), 100_000_000);

        let timed = parse_go("go movetime 1000");
        assert_eq!(
            uci_simulation_limit(&timed, 10_000, true),
            MAX_UCI_SIMULATIONS
        );
    }

    #[test]
    fn policy_softmax_temperature_is_configurable() {
        let mut state = UciState::default();
        handle_setoption("setoption name PolicySoftmaxTemp value 1.5", &mut state);
        assert_eq!(state.policy_softmax_temp, 1.5);
    }

    #[test]
    fn natural_move_limit_is_configurable() {
        let mut state = UciState::default();
        handle_setoption("setoption name Rule60MaxPly value 80", &mut state);
        assert_eq!(state.position.rule60_max_ply(), Some(80));
        handle_setoption("setoption name Sixty Move Rule value false", &mut state);
        assert_eq!(state.position.rule60_max_ply(), None);
        handle_position("position startpos", &mut state);
        assert_eq!(state.position.rule60_max_ply(), None);
    }

    #[test]
    fn repetition_draw_option_survives_position_import() {
        let mut state = UciState::default();
        assert!(state.position.repetition_draw_enabled());
        handle_setoption("setoption name RepetitionDraw value false", &mut state);
        assert!(!state.position.repetition_draw_enabled());
        handle_position("position startpos moves b0c2 b9c7", &mut state);
        assert!(!state.position.repetition_draw_enabled());
        let command = format!("position fen {}", state.position.to_fen());
        handle_position(&command, &mut state);
        assert!(!state.position.repetition_draw_enabled());
        handle_setoption("setoption name RepetitionDraw value true", &mut state);
        assert!(state.position.repetition_draw_enabled());
    }

    #[test]
    fn invalid_position_history_does_not_replace_current_state() {
        let mut state = UciState::default();
        let before = state.position.to_fen();
        handle_position(
            "position fen 2baka3/9/9/2p1r4/P8/4p1R1R/1n1cc4/B8/4A4/3K1AB2 w - - 0 1 moves h7d7",
            &mut state,
        );
        assert_eq!(state.position.to_fen(), before);
        assert_eq!(state.rule_history.len(), 1);
    }

    #[test]
    fn uci_import_accepts_external_repeated_long_check() {
        let mut position = Position::from_fen(
            "2Rakab2/8r/4c1n2/p3p1p1p/2p6/9/P3P3P/1CN1NC3/9/1RBAKArc1 b - - 0 1",
        )
        .unwrap();
        let mut history = position.initial_rule_history();
        let moves = ["g0g1", "f0e1", "g1g0", "e1f0", "g0g1"];
        apply_uci_moves(&mut position, &mut history, &moves).unwrap();

        assert_eq!(history.len(), moves.len() + 1);
        assert_eq!(position.side_to_move(), Color::Red);
        assert!(!uci_root_moves(&position, &history).is_empty());
    }

    #[test]
    fn uci_import_accepts_external_repeated_long_chase() {
        let mut position =
            Position::from_fen("2bak4/4a4/2ncb2c1/p3p2CP/9/1N1RP4/P5r2/4C4/9/2BAKA3 b - - 0 1")
                .unwrap();
        let mut history = position.initial_rule_history();
        let moves = ["c7b5", "d4d5", "b5c7", "d5d4", "c7b5"];
        apply_uci_moves(&mut position, &mut history, &moves).unwrap();

        assert_eq!(history.len(), moves.len() + 1);
        assert_eq!(position.side_to_move(), Color::Red);
        assert!(!uci_root_moves(&position, &history).is_empty());
    }

    #[test]
    fn uci_root_limits_check_chase_cycles_even_after_external_repeats() {
        let mut position =
            Position::from_fen("3k2b2/9/3a5/p7p/9/2P6/P2n4P/2C1R4/1r1KN4/3A1A3 w - - 3 36")
                .unwrap();
        let mut history = position.initial_rule_history();
        let cycle = ["d1d2", "b1b0", "d2d1", "b0b1"];
        apply_uci_moves(&mut position, &mut history, &cycle.repeat(3)).unwrap();
        assert_eq!(position.rule_outcome_with_history(&history), None);
        apply_uci_moves(&mut position, &mut history, &cycle[..3]).unwrap();
        let repeat = position.parse_uci_move("b0b1").unwrap();
        assert!(position.legal_moves().contains(&repeat));
        let root_moves = uci_root_moves(&position, &history);
        assert!(!root_moves.contains(&repeat));
        assert!(!root_moves.is_empty());
        // 导入平台已经走出的第四轮循环，也必须继续要求黑方变招。
        apply_uci_moves(&mut position, &mut history, &["b0b1", "d1d2"]).unwrap();
        let repeat = position.parse_uci_move("b1b0").unwrap();
        assert!(!uci_root_moves(&position, &history).contains(&repeat));
    }

    #[test]
    fn opening_temperature_tracks_game_ply() {
        let mut state = UciState::default();
        handle_setoption("setoption name OpeningTempPlies value 20", &mut state);
        handle_setoption("setoption name OpeningTemperature value 1.2", &mut state);
        assert_eq!(state.opening_temp_plies, 20);
        assert_eq!(state.opening_temperature, 1.2);

        handle_position("position startpos moves b2e2 b9c7", &mut state);
        assert_eq!(state.game_ply, Some(2));
        handle_position(
            "position fen rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 11",
            &mut state,
        );
        assert_eq!(state.game_ply, Some(20));
        handle_position(
            &format!("position fen {}", crate::xiangqi::STARTPOS_FEN),
            &mut state,
        );
        assert_eq!(state.game_ply, None);
    }

    #[test]
    fn opening_temperature_filters_by_q_before_visit_weighting() {
        let best = Move::new(0, 1);
        let alternate = Move::new(0, 2);
        let mut candidates = [
            AzCandidate {
                mv: best,
                visits: 80,
                q: 0.0,
                raw_prior: 0.0,
                prior: 0.0,
                policy: 0.8,
                solved: None,
                moves_left: None,
            },
            AzCandidate {
                mv: alternate,
                visits: 20,
                q: 0.0,
                raw_prior: 0.0,
                prior: 0.0,
                policy: 0.2,
                solved: None,
                moves_left: None,
            },
            AzCandidate {
                mv: Move::new(0, 3),
                visits: 19,
                q: 0.0,
                raw_prior: 0.0,
                prior: 0.0,
                policy: 0.0,
                solved: None,
                moves_left: None,
            },
            AzCandidate {
                mv: Move::new(0, 4),
                visits: 400,
                q: -0.06,
                raw_prior: 0.0,
                prior: 0.0,
                policy: 0.0,
                solved: None,
                moves_left: None,
            },
        ];
        assert_eq!(choose_opening_move(&candidates, best, 0.0, 1), best);
        let alternates = (0..1000)
            .map(|seed| choose_opening_move(&candidates, best, 1.0, seed))
            .inspect(|mv| assert!(*mv == best || *mv == alternate))
            .filter(|mv| *mv == alternate)
            .count();
        assert!((100..300).contains(&alternates));

        // 即使另一条已证胜的路线访问量更大，也沿用搜索选出的最佳着法。
        candidates[0].solved = Some(1);
        candidates[3].solved = Some(1);
        candidates[3].q = candidates[0].q;
        for seed in 0..32 {
            assert_eq!(choose_opening_move(&candidates, best, 2.0, seed), best);
        }
        for candidate in &mut candidates {
            candidate.solved = Some(-1);
        }
        for seed in 0..32 {
            assert_eq!(choose_opening_move(&candidates, best, 2.0, seed), best);
        }
    }

    #[test]
    fn human_move_delay_scales_with_policy_entropy() {
        let mut state = UciState::default();
        assert!(!state.human_move_timing);
        handle_setoption("setoption name HumanMoveTiming value true", &mut state);
        handle_setoption("setoption name HumanTimeScale value 200", &mut state);
        assert!(state.human_move_timing);
        assert_eq!(state.human_time_scale, 200);

        let concentrated = human_move_delay(&[1.0, 0.0], 100);
        let uniform = human_move_delay(&[0.5, 0.5], 100);
        assert_eq!(concentrated, Duration::ZERO);
        assert_eq!(human_move_delay(&[0.8, 0.2], 500), Duration::ZERO);
        assert!(human_move_delay(&[0.75, 0.25], 100) < Duration::from_secs(1));
        assert!(human_move_delay(&[0.6, 0.4], 100) > Duration::from_secs(4));
        assert_eq!(uniform, Duration::from_secs(5));
        assert_eq!(human_move_delay(&[0.5, 0.5], 200), uniform * 2);
        assert_eq!(human_move_delay(&[1.0], 100), Duration::ZERO);
    }

    #[test]
    fn opening_temperature_is_disabled_during_analysis() {
        let mut state = UciState::default();
        handle_setoption("setoption name OpeningTempPlies value 20", &mut state);
        handle_setoption("setoption name OpeningTemperature value 1", &mut state);
        let play = parse_go("go movetime 100");
        assert_eq!(opening_temperature_for(&state, &play), 1.0);
        for command in ["go infinite", "go mate 4"] {
            assert_eq!(opening_temperature_for(&state, &parse_go(command)), 0.0);
        }
        handle_setoption("setoption name UCI_AnalyseMode value true", &mut state);
        assert_eq!(
            opening_temperature_for(&state, &parse_go("go depth 4")),
            0.0
        );
        handle_setoption("setoption name UCI_AnalyseMode value false", &mut state);
        assert_eq!(opening_temperature_for(&state, &play), 1.0);
    }

    #[test]
    fn uci_import_preserves_repetition_history_for_value_evaluation() {
        let mut position = Position::from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        )
        .unwrap();
        let mut history = position.initial_rule_history();
        let moves = "b2e2 b9c7 b0c2 h9g7 c3c4 g6g5 a0b0 a9b9 h0i2 i6i5 h2f2 b7b5 b0b4 i9i6 c4c5 c6c5 i0h0 c5c4 b4c4 g7h5 f2h2 h5g7 h2f2 g7h5 f2h2 h5g7 h2f2 g7h5 f2h2";
        let moves = moves.split_whitespace().collect::<Vec<_>>();

        apply_uci_moves(&mut position, &mut history, &moves).unwrap();

        assert_eq!(history.len(), moves.len() + 1);
        assert_eq!(position.side_to_move(), Color::Black);
        assert!(crate::az::rule_context_features(&position, &history)[1] > 0.0);
    }
}
