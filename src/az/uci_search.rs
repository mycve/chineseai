//! UCI 搜索与多 PV 提取，不改变自博弈搜索路径。
use super::*;
use std::collections::BinaryHeap;

const MAX_UCI_TREE_NODES: usize = 100_000;
const DEFENSE_INTERVAL: usize = 256;
const DEFENSE_MAX_PLIES: usize = 7;
const DEFENSE_NODES_PER_MOVE: usize = 768;
const DEFENSE_EARLY_MOVES: usize = 4;
const DEFENSE_MAX_MOVES: usize = 8;
const DEFENSE_FINAL_WINDOW: Duration = Duration::from_millis(2);

pub(crate) struct AzUciPv {
    pub moves: Vec<Move>,
    pub wdl: [f32; 3],
    pub q: f32,
    pub proven: Option<i8>,
}

pub(crate) struct AzUciSearchResult {
    pub search: AzSearchResult,
    pub variations: Vec<AzUciPv>,
    pub defensive_mates: Vec<(Move, mate::MateSolution)>,
}

struct DefensiveMateSearch {
    limits: mate::MateSearchLimits,
    checked: Vec<Move>,
    proofs: Vec<(Move, mate::MateSolution)>,
}

impl DefensiveMateSearch {
    fn new(model: &AzNnue) -> Self {
        Self {
            limits: mate::MateSearchLimits {
                max_plies: model.mate_search_plies.min(DEFENSE_MAX_PLIES),
                max_nodes: model.mate_search_nodes.min(DEFENSE_NODES_PER_MOVE),
            },
            checked: Vec::new(),
            proofs: Vec::new(),
        }
    }

    fn check_preferred_move(
        &mut self,
        tree: &mut AzTree<'_>,
        control: &AzSearchControl,
        move_limit: usize,
    ) {
        if self.limits.max_plies == 0 || tree.node_children(tree.root).len() < 2 {
            return;
        }
        while self.checked.len() < move_limit
            && tree.nodes[tree.root].solved.is_none()
            && !control.should_stop()
        {
            let Some(index) = tree.selected_root_child() else {
                return;
            };
            let child = &tree.node_children(tree.root)[index];
            let Some(child_node) = child.child_node() else {
                return;
            };
            let mv = child.mv;
            if tree.child_solved(child).is_some() || self.checked.contains(&mv) {
                return;
            }
            self.checked.push(mv);
            let node = &tree.nodes[child_node];
            tree.rule_history_scratch.push(
                node.rule_entry
                    .expect("root child has a rule history entry"),
            );
            let outcome = mate::search_root_mate_profiled_controlled(
                &node.position,
                &tree.rule_history_scratch,
                self.limits,
                Some(control),
            );
            tree.rule_history_scratch.pop();
            let Some(proof) = outcome.solution else {
                return;
            };
            // 子节点轮到对手行棋，+1 表示对手具有强制胜法。
            tree.nodes[child_node].proven_moves_left = Some(proof.plies);
            tree.set_proven(child_node, 1);
            tree.update_solved(tree.root);
            self.proofs.push((mv, proof));
        }
    }
}

impl AzTree<'_> {
    fn compact_uci_tree(&mut self, keep: usize) {
        let mut selected = Vec::with_capacity(keep);
        let mut map = vec![NO_CHILD; self.nodes.len()];
        let mut queue = BinaryHeap::new();
        queue.push((u32::MAX, u32::MAX, 0usize));
        while selected.len() < keep {
            let Some((_, depth_priority, index)) = queue.pop() else {
                break;
            };
            map[index] = selected.len() as u32;
            selected.push(index);
            for child in self.node_children(index) {
                if let Some(next) = child.child_node() {
                    let priority = if self.child_solved(child).is_some() {
                        u32::MAX
                    } else {
                        child.visits
                    };
                    queue.push((priority, depth_priority - 1, next));
                }
            }
        }
        let old_nodes = std::mem::take(&mut self.nodes);
        let old_children = std::mem::take(&mut self.children);
        let old_accumulators = std::mem::take(&mut self.accumulator_arena);
        self.nodes = Vec::with_capacity(selected.len());
        self.children = Vec::new();
        self.accumulator_arena = old_accumulators[..2 * self.model.hidden_size].to_vec();
        for (new_index, old_index) in selected.into_iter().enumerate() {
            let mut node = old_nodes[old_index].clone();
            node.parent = if new_index == 0 {
                NO_CHILD
            } else {
                map[node.parent as usize]
            };
            if new_index > 0 {
                let start = node.accumulator_offset as usize;
                node.accumulator_offset = self.accumulator_arena.len() as u32;
                self.accumulator_arena.extend_from_slice(
                    &old_accumulators[start..start + 2 * self.model.hidden_size],
                );
            }
            let start = node.children_offset as usize;
            node.children_offset = self.children.len() as u32;
            for child in &old_children[start..start + node.children_len as usize] {
                let mut child = child.clone();
                if let Some(next) = child.child_node() {
                    child.child = map[next];
                }
                self.children.push(child);
            }
            self.nodes.push(node);
        }
    }

    fn uci_snapshot(&self, used: usize, multipv: usize) -> AzUciSearchResult {
        let search = self.search_result(used);
        let mut ranked = search.candidates.iter().collect::<Vec<_>>();
        ranked.sort_by(|a, b| {
            b.proof_priority()
                .cmp(&a.proof_priority())
                .then_with(|| b.visits.cmp(&a.visits))
                .then_with(|| b.q.total_cmp(&a.q))
        });
        if let Some(best) = search.best_move {
            if let Some(index) = ranked.iter().position(|candidate| candidate.mv == best) {
                let first = ranked.remove(index);
                ranked.insert(0, first);
            }
        }
        let variations = ranked
            .into_iter()
            .take(multipv.max(1))
            .map(|candidate| {
                let child = self
                    .node_children(self.root)
                    .iter()
                    .find(|child| child.mv == candidate.mv)
                    .unwrap();
                let wdl = if let Some(value) = self.child_solved(child) {
                    scalar_terminal_wdl(value as f32)
                } else if child.visits > 0 {
                    child.value_wdl_sum.map(|v| v / child.visits as f32)
                } else {
                    search.value_wdl
                };
                let mut moves = vec![child.mv];
                let mut next = child.child_node();
                while moves.len() < self.max_depth.min(128) {
                    let Some(node) = next else { break };
                    let Some(index) = self.best_root_child(node) else {
                        break;
                    };
                    let child = &self.node_children(node)[index];
                    moves.push(child.mv);
                    next = child.child_node();
                }
                AzUciPv {
                    moves,
                    wdl,
                    q: wdl_utility(wdl, self.draw_score),
                    proven: self.child_solved(child),
                }
            })
            .collect();
        AzUciSearchResult {
            search,
            variations,
            defensive_mates: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_uci(
    position: &Position,
    history: Vec<RuleHistoryEntry>,
    root_moves: Vec<Move>,
    model: &AzNnue,
    limits: AzSearchLimits,
    control: &AzSearchControl,
    defensive_mate_search: bool,
    multipv: usize,
    mut progress: impl FnMut(&AzUciSearchResult),
) -> AzUciSearchResult {
    let mut tree = AzTree::new(position.clone(), history, Some(root_moves), model, limits);
    tree.adjudicate_root_rules = false;
    tree.search_control = Some(control.clone());
    tree.expand(0);
    tree.prove_root_mate(position, model);
    let mut defense = defensive_mate_search.then(|| DefensiveMateSearch::new(model));
    let mut final_defense_checked = false;
    let mut used = 0usize;
    let mut last_progress = Instant::now();
    if tree.nodes[0].children_len > 0 {
        for _ in 0..limits.simulations {
            if control.should_stop() {
                break;
            }
            if tree.nodes.len() >= MAX_UCI_TREE_NODES {
                tree.compact_uci_tree(MAX_UCI_TREE_NODES / 2);
            }
            tree.simulate(0, 0);
            used += 1;
            // 在主搜索期间检查，使限时对弈的证明也受同一个截止时间约束。
            if let Some(defense) = &mut defense
                && used.is_multiple_of(SEARCH_PROGRESS_POLL_SIMULATIONS)
            {
                let near_deadline = !final_defense_checked
                    && control.deadline.is_some_and(|deadline| {
                        deadline.saturating_duration_since(Instant::now()) <= DEFENSE_FINAL_WINDOW
                    });
                if near_deadline || used.is_multiple_of(DEFENSE_INTERVAL) {
                    let move_limit = if near_deadline {
                        final_defense_checked = true;
                        DEFENSE_MAX_MOVES
                    } else {
                        DEFENSE_EARLY_MOVES
                    };
                    defense.check_preferred_move(&mut tree, control, move_limit);
                }
            }
            if tree.nodes[0].solved.is_some() {
                break;
            }
            if used % SEARCH_PROGRESS_POLL_SIMULATIONS == 0
                && last_progress.elapsed() >= SEARCH_PROGRESS_INTERVAL
            {
                progress(&tree.uci_snapshot(used, multipv));
                last_progress = Instant::now();
            }
        }
    }
    let defensive_mates = if let Some(mut defense) = defense {
        defense.check_preferred_move(&mut tree, control, DEFENSE_MAX_MOVES);
        defense.proofs
    } else {
        Vec::new()
    };
    let mut result = tree.uci_snapshot(used, multipv);
    result.defensive_mates = defensive_mates;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(
        position: &Position,
        history: Vec<RuleHistoryEntry>,
        model: &AzNnue,
        limits: AzSearchLimits,
    ) -> AzUciSearchResult {
        let control = AzSearchControl::new(Arc::new(AtomicBool::new(false)), None);
        search_uci(
            position,
            history.clone(),
            position.legal_moves_with_rules(&history),
            model,
            limits,
            &control,
            true,
            4,
            |_| {},
        )
    }

    fn validate_pvs(position: &Position, history: &[RuleHistoryEntry], report: &AzUciSearchResult) {
        assert_eq!(report.variations.len(), 4);
        assert_eq!(
            report.variations[0].moves[0],
            report.search.best_move.unwrap()
        );
        let mut first_moves = Vec::new();
        for pv in &report.variations {
            assert!(!first_moves.contains(&pv.moves[0]));
            first_moves.push(pv.moves[0]);
            let mut position = position.clone();
            let mut history = history.to_vec();
            for &mv in &pv.moves {
                assert!(position.legal_moves_with_rules(&history).contains(&mv));
                let entry = position.rule_history_entry_after_move(mv);
                position.make_move(mv);
                history.push(entry);
            }
        }
    }

    #[test]
    fn defensive_mate_proof_rejects_a_visited_move_from_a_pikafish_loss() {
        let position =
            Position::from_fen("2b2kb2/4a4/9/8p/p8/2r3p2/8P/N5c2/3r5/2B1KA3 w - - 0 1").unwrap();
        let bad = position.parse_uci_move("a2c1").unwrap();
        let alternative = position.parse_uci_move("a2c3").unwrap();
        let mut model = AzNnue::random(16, 42);
        model.mate_search_plies = 7;
        let options = AzSearchLimits::default();
        let history = position.initial_rule_history();
        let mut tree = AzTree::new(
            position.clone(),
            history.clone(),
            Some(vec![bad, alternative]),
            &model,
            options,
        );
        tree.expand(0);
        let bad_index = tree
            .node_children(0)
            .iter()
            .position(|c| c.mv == bad)
            .unwrap();
        tree.simulate_child(0, bad_index, 1);
        assert_eq!(tree.search_result(1).best_move, Some(bad));

        let stop = Arc::new(AtomicBool::new(true));
        let control = AzSearchControl::new(stop.clone(), None);
        let mut defense = DefensiveMateSearch::new(&model);
        defense.check_preferred_move(&mut tree, &control, DEFENSE_MAX_MOVES);
        assert!(defense.checked.is_empty());

        stop.store(false, Ordering::Relaxed);
        defense.check_preferred_move(&mut tree, &control, DEFENSE_MAX_MOVES);
        let [(rejected, proof)] = defense.proofs.as_slice() else {
            panic!("expected one proven refutation");
        };
        assert_eq!(*rejected, bad);
        assert_eq!(proof.mv.to_string(), "c4e4");
        assert_eq!(proof.plies, 3);
        let result = tree.search_result(1);
        assert_eq!(result.best_move, Some(alternative));
        let rejected = result.candidates.iter().find(|c| c.mv == bad).unwrap();
        assert_eq!(rejected.solved, Some(-1));
        assert_eq!(tree.rule_history_scratch.len(), history.len());
    }

    /// UCI 搜索走的是自己的建树循环（`tree.expand(0)`），所以连杀证明也必须在这里生效，
    /// 否则 `go mate N` 会静默退化成普通 MCTS。
    #[test]
    fn uci_search_applies_root_mate_proof() {
        let position = Position::from_fen(
            "2bakab2/9/5r1c1/p1PRC1p2/4P2nP/6P2/4N1r2/7c1/4A4/2BAK1B1R b - - 0 1",
        )
        .unwrap();
        let history = position.initial_rule_history();
        let limits = AzSearchLimits {
            simulations: 64,
            ..Default::default()
        };

        let plain_model = AzNnue::random(16, 20260929);
        let plain = run(&position, history.clone(), &plain_model, limits);
        assert_ne!(
            plain.search.best_move.map(|mv| mv.to_uci()),
            Some("h2h0".to_owned()),
            "普通 MCTS 在这个局面证明不出 mate-in-8（具体走哪手由随机权重决定，不作断言）"
        );
        assert!(plain.variations[0].proven.is_none());

        let mut mate_model = plain_model;
        mate_model.mate_search_plies = 15;
        let proven = run(&position, history, &mate_model, limits);
        assert_eq!(
            proven.search.best_move.map(|mv| mv.to_uci()),
            Some("h2h0".to_owned())
        );
        assert_eq!(proven.variations[0].moves[0].to_uci(), "h2h0");
        assert_eq!(proven.variations[0].proven, Some(1));
    }

    #[test]
    fn compacted_tree_keeps_legal_pvs_and_can_continue_searching() {
        let model = AzNnue::random(16, 20260928);
        let position = Position::startpos();
        let history = position.initial_rule_history();
        let limits = AzSearchLimits {
            simulations: 1024,
            ..Default::default()
        };
        let mut tree = AzTree::new(
            position.clone(),
            history.clone(),
            Some(position.legal_moves_with_rules(&history)),
            &model,
            limits,
        );
        tree.adjudicate_root_rules = false;
        tree.expand(0);
        for _ in 0..1024 {
            tree.simulate(0, 0);
        }
        let before = tree.nodes[0].visits;
        let original_nodes = tree.nodes.len();
        assert!(original_nodes > 32);
        tree.compact_uci_tree(original_nodes / 2);
        assert_eq!(tree.nodes.len(), original_nodes / 2);
        assert_eq!(tree.nodes[0].visits, before);
        for (index, node) in tree.nodes.iter().enumerate() {
            if index > 0 {
                assert!((node.parent as usize) < index);
            }
            let expected = AzEvalAccumulator::new(&model, &node.position).into_hidden_sum();
            let offset = node.accumulator_offset as usize;
            for (actual, expected) in tree.accumulator_arena[offset..offset + 2 * model.hidden_size]
                .iter()
                .zip(&expected)
            {
                assert!((actual - expected).abs() < 1e-5);
            }
            for child in tree.node_children(index) {
                if let Some(next) = child.child_node() {
                    assert_eq!(tree.nodes[next].parent as usize, index);
                }
            }
        }
        for _ in 0..128 {
            tree.simulate(0, 0);
        }
        assert!(tree.nodes[0].visits > before);
        validate_pvs(&position, &history, &tree.uci_snapshot(128, 4));
    }

    #[test]
    fn multipv_matches_fresh_search() {
        let model = AzNnue::random(16, 20260928);
        let position = Position::startpos();
        let history = position.initial_rule_history();
        let limits = AzSearchLimits {
            simulations: 512,
            ..Default::default()
        };
        let first = run(&position, history.clone(), &model, limits);
        let fresh = alphazero_search_external_root_controlled_with_progress(
            &position,
            Some(history.clone()),
            Some(position.legal_moves_with_rules(&history)),
            &model,
            limits,
            None,
            None,
        );
        assert_eq!(first.search.best_move, fresh.best_move);
        assert_eq!(first.search.value_wdl, fresh.value_wdl);
        for (actual, expected) in first.search.candidates.iter().zip(&fresh.candidates) {
            assert_eq!(actual.mv, expected.mv);
            assert_eq!(actual.visits, expected.visits);
            assert_eq!(actual.q, expected.q);
        }
        validate_pvs(&position, &history, &first);
        assert_eq!(first.search.simulations, 512);
        assert!(first.variations[0].moves.len() >= 2);
    }
}
