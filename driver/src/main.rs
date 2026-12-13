//! The version 1 driver: input and output around `regd_core`, not itself verified.
//!
//! It only:
//! 1. Reading CLI inputs / NYSDOT CSV files.
//! 2. Quantizing raw floating-point NYSDOT speeds once at the ingestion boundary.
//! 3. Calling `regd_core` runtime precondition checks (`validate_config`, `validate_state`,
//!    `validate_round`) and rejecting invalid inputs rather than running silently.
//! 4. Invoking `regd_core` (`step_fx`, `aggregate_shards`, `speed_to_travel_time_fx`, `parse_i64_bytes`).

use regd_core::{
    aggregate_shards, bound_fx, parse_i64_bytes, scale_fx, speed_to_travel_time_fx, step_fx,
    validate_config, validate_round, validate_state, FxConfig,
};
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::process;

fn parse_i64_tokens(line: &str) -> Result<Vec<i64>, String> {
    let mut out = Vec::new();
    for tok in line.split_whitespace() {
        match parse_i64_bytes(tok.as_bytes()) {
            Some(v) => out.push(v),
            None => return Err(format!("PARSE_ERROR: invalid integer token '{tok}'")),
        }
    }
    Ok(out)
}

fn parse_usize_token(line: &str) -> Result<usize, String> {
    match parse_i64_bytes(line.trim().as_bytes()) {
        Some(v) if v >= 0 => Ok(v as usize),
        _ => Err(format!("PARSE_ERROR: invalid usize '{line}'")),
    }
}

fn parse_config_line(line: &str) -> Result<FxConfig, String> {
    let xs = parse_i64_tokens(line)?;
    if xs.len() != 7 || xs[0] < 0 || xs[1] < 0 || xs[6] < 0 {
        return Err("PARSE_ERROR: config requires 7 integer fields".to_string());
    }
    Ok(FxConfig {
        dim: xs[0] as usize,
        frac_bits: xs[1] as u32,
        time_bound: xs[2],
        theta_min_fx: xs[3],
        theta_max_fx: xs[4],
        eta_fx: xs[5],
        max_obs: xs[6] as usize,
    })
}

fn run_single_trace(lines: &[String]) -> Result<String, String> {
    if lines.len() < 3 {
        return Err("PARSE_ERROR: empty input".to_string());
    }
    let cfg = parse_config_line(&lines[0])?;
    if !validate_config(&cfg) {
        return Err("INVALID: config".to_string());
    }
    let mut theta = parse_i64_tokens(&lines[1])?;
    if !validate_state(&cfg, &theta) {
        return Err("INVALID: state".to_string());
    }
    let n_rounds = parse_usize_token(&lines[2])?;
    let mut cursor = 3usize;
    for _ in 0..n_rounds {
        if cursor >= lines.len() {
            return Err("PARSE_ERROR: missing round count".to_string());
        }
        let n_obs = parse_usize_token(&lines[cursor])?;
        cursor += 1;
        if cursor + n_obs > lines.len() {
            return Err("PARSE_ERROR: truncated observations".to_string());
        }
        let mut obs_flat = Vec::with_capacity(n_obs.saturating_mul(cfg.dim));
        for row_line in &lines[cursor..cursor + n_obs] {
            let row = parse_i64_tokens(row_line)?;
            if row.len() != cfg.dim {
                return Err("INVALID: round".to_string());
            }
            obs_flat.extend_from_slice(&row);
        }
        cursor += n_obs;
        if !validate_round(&cfg, &obs_flat, n_obs) {
            return Err("INVALID: round".to_string());
        }
        theta = step_fx(&cfg, &theta, &obs_flat, n_obs);
        if !validate_state(&cfg, &theta) {
            return Err("INVARIANT_FAILURE: post-step state invalid".to_string());
        }
    }
    let fx_str = theta
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(format!("OK|{fx_str}"))
}

fn fc_to_corridor(fc: &str) -> Option<usize> {
    match fc.trim() {
        "1" | "01" | "11" => Some(0),                   // Interstate
        "12" => Some(1),                                // Freeway & Expressway
        "2" | "02" | "14" => Some(2),                   // Principal Arterial - Other
        "6" | "06" | "7" | "07" | "16" | "17" => Some(3), // Minor Arterial & Collector
        _ => None,
    }
}

/// Deterministic splitmix64 PRNG purely for sampling NYSDOT observations in empirical runs.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn run_nysdot_csv(path: &str, rounds: usize, batch_size: usize) -> Result<(), String> {
    let cfg = FxConfig {
        dim: 4,
        frac_bits: 16,
        time_bound: 120,
        theta_min_fx: 5 * 65536,
        theta_max_fx: 60 * 65536,
        eta_fx: 32768,
        max_obs: 100_000,
    };
    if !validate_config(&cfg) {
        return Err("INVALID: NYSDOT config".to_string());
    }
    let scale = scale_fx(cfg.frac_bits);
    let b_fx = bound_fx(&cfg);

    let file = File::open(path).map_err(|e| format!("IO error opening {path}: {e}"))?;
    let reader = BufReader::new(file);
    let mut lines_iter = reader.lines();
    let header_line = lines_iter
        .next()
        .ok_or_else(|| "Empty NYSDOT CSV".to_string())?
        .map_err(|e| format!("IO error reading header: {e}"))?;
    let headers: Vec<&str> = header_line.split(',').map(|s| s.trim()).collect();
    let fc_idx = headers
        .iter()
        .position(|&h| h == "FC")
        .ok_or_else(|| "Missing FC column".to_string())?;
    let aadt_idx = headers
        .iter()
        .position(|&h| h == "AADT")
        .ok_or_else(|| "Missing AADT column".to_string())?;
    let spd_idx = headers
        .iter()
        .position(|&h| h == "AVG_SPEED")
        .ok_or_else(|| "Missing AVG_SPEED column".to_string())?;

    let mut corridors: [Vec<i64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut total_rows = 0usize;
    let mut skipped_rows = 0usize;

    for line_res in lines_iter {
        let line = line_res.map_err(|e| format!("IO error: {e}"))?;
        total_rows += 1;
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() <= fc_idx.max(aadt_idx).max(spd_idx) {
            skipped_rows += 1;
            continue;
        }
        let Some(c_idx) = fc_to_corridor(fields[fc_idx]) else {
            skipped_rows += 1;
            continue;
        };
        let Ok(aadt) = fields[aadt_idx].trim().parse::<f64>() else {
            skipped_rows += 1;
            continue;
        };
        let Ok(spd) = fields[spd_idx].trim().parse::<f64>() else {
            skipped_rows += 1;
            continue;
        };
        if !aadt.is_finite() || !spd.is_finite() || aadt <= 0.0 || spd < 5.0 {
            skipped_rows += 1;
            continue;
        }
        // Single float-to-fixed-point quantization at the unverified ingestion boundary.
        let spd_fx = (spd * (scale as f64)).round() as i64;
        // Pure verified integer division & clipping inside `core/`.
        let tt_fx = speed_to_travel_time_fx(spd_fx, scale, b_fx);
        corridors[c_idx].push(tt_fx);
    }

    for (idx, bucket) in corridors.iter().enumerate() {
        if bucket.is_empty() {
            return Err(format!("INVALID: empty corridor bucket {idx}"));
        }
    }

    println!(
        "NYSDOT ingested {total_rows} rows (skipped {skipped_rows}): corridor counts = [{}, {}, {}, {}]",
        corridors[0].len(),
        corridors[1].len(),
        corridors[2].len(),
        corridors[3].len()
    );

    let mut theta = vec![20 * scale, 20 * scale, 20 * scale, 20 * scale];
    if !validate_state(&cfg, &theta) {
        return Err("INVALID: initial state".to_string());
    }

    let mut rng_state: u64 = 42;
    for t in 0..rounds {
        // Construct 3 shards (including an empty middle shard) to exercise sharded aggregation.
        let mut shard0 = Vec::with_capacity(batch_size * cfg.dim);
        let shard1: Vec<i64> = Vec::new();
        let mut shard2 = Vec::with_capacity(batch_size * cfg.dim);
        for i in 0..batch_size {
            let target = if (i & 1) == 0 { &mut shard0 } else { &mut shard2 };
            for c in 0..cfg.dim {
                let bucket = &corridors[c];
                let pick = (next_u64(&mut rng_state) as usize) % bucket.len();
                target.push(bucket[pick]);
            }
        }
        let obs_flat = aggregate_shards(&[shard0, shard1, shard2]);
        if !validate_round(&cfg, &obs_flat, batch_size) {
            return Err(format!("INVALID: round {t}"));
        }
        theta = step_fx(&cfg, &theta, &obs_flat, batch_size);
        if !validate_state(&cfg, &theta) {
            return Err(format!("INVARIANT_FAILURE: state after round {t}"));
        }
    }

    let scale_f = scale as f64;
    println!(
        "After {rounds} REGD rounds (n={batch_size}/round): theta_fx={:?}, theta_min10mi=[{:.4}, {:.4}, {:.4}, {:.4}]",
        theta,
        theta[0] as f64 / scale_f,
        theta[1] as f64 / scale_f,
        theta[2] as f64 / scale_f,
        theta[3] as f64 / scale_f,
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--nysdot-csv" {
        let path = &args[2];
        let rounds = args
            .get(3)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(20);
        let batch_size = args
            .get(4)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256);
        if let Err(e) = run_nysdot_csv(path, rounds, batch_size) {
            eprintln!("{e}");
            process::exit(1);
        }
        return;
    }

    let mut raw = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut raw) {
        eprintln!("IO error: {e}");
        process::exit(1);
    }
    let batch_mode = args.iter().any(|a| a == "--batch");
    if batch_mode {
        let mut current = Vec::new();
        for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if line == "---" {
                if !current.is_empty() {
                    match run_single_trace(&current) {
                        Ok(s) => println!("{s}"),
                        Err(e) => println!("ERR|{e}"),
                    }
                    current.clear();
                }
            } else {
                current.push(line.to_string());
            }
        }
        if !current.is_empty() {
            match run_single_trace(&current) {
                Ok(s) => println!("{s}"),
                Err(e) => println!("ERR|{e}"),
            }
        }
    } else {
        let lines: Vec<String> = raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        match run_single_trace(&lines) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                process::exit(1);
            }
        }
    }
}
