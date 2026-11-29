use chineseai::{
    pikafish::paired::{Player, play},
    xiangqi::Color,
};
use clap::{ArgGroup, Parser};
use rayon::prelude::*;
use std::{fs, io, path::PathBuf, time::SystemTime};

#[derive(Parser)]
#[command(about = "正常开局换色整盘对照。TSV 棋谱写入标准输出，胜和负写入标准错误。")]
#[command(group(ArgGroup::new("rival").required(true).args(["rival_model", "pikafish"])))]
struct Args {
    #[arg(long)]
    uci: PathBuf,
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    openings: PathBuf,
    #[arg(long)]
    rival_model: Option<PathBuf>,
    #[arg(long, requires = "pikafish_net")]
    pikafish: Option<PathBuf>,
    #[arg(long, requires = "pikafish")]
    pikafish_net: Option<PathBuf>,
    #[arg(long, default_value_t = 120, value_parser = clap::value_parser!(u64).range(1..))]
    movetime_ms: u64,
    #[arg(long, default_value_t = 1)]
    jobs: usize,
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    if args.jobs == 0 {
        return Err(io::Error::other("jobs 必须大于零"));
    }
    let candidate = Player {
        binary: &args.uci,
        weights: &args.model,
        pikafish: false,
    };
    let rival = match (&args.rival_model, &args.pikafish, &args.pikafish_net) {
        (Some(model), None, None) => Player {
            binary: &args.uci,
            weights: model,
            pikafish: false,
        },
        (None, Some(binary), Some(weights)) => Player {
            binary,
            weights,
            pikafish: true,
        },
        _ => return Err(io::Error::other("请选择一个对手")),
    };
    let input = fs::read_to_string(&args.openings)?;
    let mut entries = Vec::new();
    for line in input.lines() {
        let (id, history) = line
            .split_once('\t')
            .ok_or_else(|| io::Error::other("需要两列：开局编号和空格分隔的 UCI 着法"))?;
        entries.push((
            id,
            history
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>(),
        ));
    }
    if entries.is_empty() {
        return Err(io::Error::other("开局文件为空"));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.jobs)
        .build()
        .map_err(io::Error::other)?;
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let name = format!("chineseai-match-{}-{stamp}", std::process::id());
    let mut dir = std::env::temp_dir().join(&name);
    if let Err(err) = fs::create_dir(&dir) {
        if err.kind() != io::ErrorKind::PermissionDenied {
            return Err(err);
        }
        dir = std::env::current_dir()?.join(name);
        fs::create_dir(&dir)?;
    }
    let results = pool.install(|| {
        entries
            .par_iter()
            .enumerate()
            .map(|(i, (id, prefix))| {
                let colors = if i % 2 == 0 {
                    [Color::Red, Color::Black]
                } else {
                    [Color::Black, Color::Red]
                };
                colors
                    .into_iter()
                    .map(|color| {
                        let game = play(&candidate, &rival, color, prefix, args.movetime_ms, &dir)
                            .map_err(|e| io::Error::other(format!("{id}/{color:?}: {e}")))?;
                        Ok((*id, color, prefix, game))
                    })
                    .collect::<io::Result<Vec<_>>>()
            })
            .collect::<io::Result<Vec<_>>>()
    });
    fs::remove_dir(&dir)?;
    let mut counts = [0; 3];
    println!("opening\tside\tmovetime_ms\tresult\treason\topening_moves\tcontinuation");
    for (id, color, prefix, game) in results?.into_iter().flatten() {
        counts[match game.result {
            'W' => 0,
            'D' => 1,
            _ => 2,
        }] += 1;
        println!(
            "{id}\t{color:?}\t{}\t{}\t{}\t{}\t{}",
            args.movetime_ms,
            game.result,
            game.reason,
            prefix.join(" "),
            game.continuation.join(" ")
        );
    }
    eprintln!("{} 胜 {} 和 {} 负", counts[0], counts[1], counts[2]);
    Ok(())
}
