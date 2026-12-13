//! One deployment's MapReduce job over Hadoop Streaming, with the verified reducer (`Spec.V2`).
//!
//! Thin unverified I/O shell: it parses text, checks preconditions with `regd_core`'s runtime
//! validators, and calls the verified functions. All arithmetic on minutes (clipping, sums,
//! the mean, the box) happens in `regd_core` (`route_partial`, `merge_partials`,
//! `finalize_route`), whose extracted Lean model is proved against `Spec.V2` (in the
//! verification repository, `proofs/Refinement/V2/Reducer.lean`).
//!
//! Modes (lines are tab-separated; input to `combine`, `reduce` and `finalize` sorted by route):
//!
//!   map       route  minutes     ->  route  count  total     (minutes as decimal text)
//!   combine   route  count total ->  route  count  total     (same as reduce; for -combiner)
//!   reduce    route  count total ->  route  count  total
//!   finalize  route  count total ->  route  count  estimate  (every route in --box, 0..d-1)
//!
//! Options: --scale N (a power of ten; default 1000), --time-bound MIN (default 240),
//! --max-trips N (default 1000000000), --box FILE (finalize: `route lo hi` per line, fixed point).
//!
//! The study's trips are written with three decimals (`sim/trips.py`), so with --scale 1000 the
//! map step represents every trip's minutes exactly: no rounding happens anywhere before the
//! one integer division in `finalize_route`.

use regd_core::{
    finalize_route, merge_partials, parse_i64_bytes, route_partial, validate_partial,
    validate_route_box, validate_route_config, RouteConfig, RoutePartial, COORD_BOUND_VAL,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::process;

fn fail(msg: String) -> ! {
    eprintln!("route_job: {msg}");
    process::exit(2);
}

/// Decimal text to fixed point with `scale = 10^digits`, exactly, or an error.
/// Accepts an optional sign, digits, and at most `digits` decimals.
fn parse_decimal(text: &str, scale: i64, digits: u32) -> Result<i64, String> {
    let (neg, body) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let (int_part, frac_part) = match body.split_once('.') {
        Some((i, f)) => (i, f),
        None => (body, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return Err(format!("not a number: '{text}'"));
    }
    if frac_part.len() > digits as usize {
        return Err(format!("more than {digits} decimals: '{text}'"));
    }
    let int_val = if int_part.is_empty() {
        0
    } else {
        parse_i64_bytes(int_part.as_bytes()).ok_or(format!("not a number: '{text}'"))?
    };
    if int_val < 0 || int_part.starts_with('+') || int_part.starts_with('-') {
        return Err(format!("not a number: '{text}'"));
    }
    let mut frac_val = 0i64;
    let mut pad = digits as usize - frac_part.len();
    if !frac_part.is_empty() {
        if !frac_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("not a number: '{text}'"));
        }
        frac_val = parse_i64_bytes(frac_part.as_bytes()).ok_or(format!("not a number: '{text}'"))?;
    }
    while pad > 0 {
        frac_val *= 10;
        pad -= 1;
    }
    let magnitude = int_val
        .checked_mul(scale)
        .and_then(|x| x.checked_add(frac_val))
        .ok_or(format!("out of range: '{text}'"))?;
    if magnitude > COORD_BOUND_VAL {
        return Err(format!("out of range: '{text}'"));
    }
    Ok(if neg { -magnitude } else { magnitude })
}

fn parse_int(text: &str, what: &str) -> i64 {
    parse_i64_bytes(text.trim().as_bytes()).unwrap_or_else(|| fail(format!("bad {what}: '{text}'")))
}

fn parse_route(text: &str) -> u64 {
    let r = parse_int(text, "route");
    if r < 0 {
        fail(format!("bad route: '{text}'"));
    }
    r as u64
}

struct Options {
    mode: String,
    cfg: RouteConfig,
    digits: u32,
    box_path: Option<String>,
}

fn options() -> Options {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().cloned().unwrap_or_else(|| fail("usage: route_job map|combine|reduce|finalize [options]".into()));
    let mut cfg = RouteConfig { scale: 1000, time_bound: 240, max_trips: 1_000_000_000 };
    let mut box_path = None;
    let mut i = 1;
    while i < args.len() {
        let value = args.get(i + 1).unwrap_or_else(|| fail(format!("{} needs a value", args[i])));
        match args[i].as_str() {
            "--scale" => cfg.scale = parse_int(value, "--scale"),
            "--time-bound" => cfg.time_bound = parse_int(value, "--time-bound"),
            "--max-trips" => cfg.max_trips = parse_int(value, "--max-trips").max(0) as u64,
            "--box" => box_path = Some(value.clone()),
            other => fail(format!("unknown option {other}")),
        }
        i += 2;
    }
    if !validate_route_config(&cfg) {
        fail("invalid configuration (Spec.V2.RouteConfig.Valid)".into());
    }
    let mut digits = 0u32;
    let mut s = cfg.scale;
    while s > 1 && s % 10 == 0 {
        s /= 10;
        digits += 1;
    }
    if s != 1 {
        fail("--scale must be a power of ten".into());
    }
    Options { mode, cfg, digits, box_path }
}

/// Reads `route \t a \t b` lines, calling `group` once per run of equal routes.
fn for_each_group<F: FnMut(u64, Vec<(String, String)>)>(mut group: F) {
    let stdin = io::stdin();
    let mut current: Option<u64> = None;
    let mut rows: Vec<(String, String)> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line.unwrap_or_else(|e| fail(format!("read error: {e}")));
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split('\t');
        let (r, a) = (fields.next().unwrap_or(""), fields.next().unwrap_or_else(|| fail(format!("bad line: '{line}'"))));
        let b = fields.next().unwrap_or("").to_string();
        let route = parse_route(r);
        if current != Some(route) {
            if let Some(prev) = current {
                group(prev, std::mem::take(&mut rows));
            }
            current = Some(route);
        }
        rows.push((a.to_string(), b));
    }
    if let Some(prev) = current {
        group(prev, rows);
    }
}

/// Merges a route's partials with the verified `merge_partials`, after checking each with
/// `validate_partial` and that the counts add up to at most `max_trips` (so no merge overflows).
fn merge_group(cfg: &RouteConfig, rows: &[(String, String)]) -> RoutePartial {
    let mut acc = RoutePartial { count: 0, total: 0 };
    for (count, total) in rows {
        let c = parse_int(count, "count");
        if c < 0 {
            fail(format!("bad count: '{count}'"));
        }
        let p = RoutePartial { count: c as u64, total: parse_int(total, "total") };
        if !validate_partial(cfg, p) {
            fail(format!("invalid partial: count {count}, total {total}"));
        }
        match acc.count.checked_add(p.count) {
            Some(n) if n <= cfg.max_trips => {}
            _ => fail("a route has more than --max-trips trips".into()),
        }
        acc = merge_partials(acc, p);
    }
    acc
}

fn main() {
    let opts = options();
    let cfg = opts.cfg;
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    match opts.mode.as_str() {
        "map" => {
            for_each_group(|route, rows| {
                let minutes: Vec<i64> = rows
                    .iter()
                    .map(|(m, _)| parse_decimal(m.trim(), cfg.scale, opts.digits).unwrap_or_else(|e| fail(e)))
                    .collect();
                // route_partial requires at most max_trips trips per call.
                for chunk in minutes.chunks(cfg.max_trips.min(1 << 20) as usize) {
                    let p = route_partial(&cfg, chunk);
                    writeln!(out, "{route}\t{}\t{}", p.count, p.total).unwrap();
                }
            });
        }
        "combine" | "reduce" => {
            for_each_group(|route, rows| {
                let p = merge_group(&cfg, &rows);
                writeln!(out, "{route}\t{}\t{}", p.count, p.total).unwrap();
            });
        }
        "finalize" => {
            let path = opts.box_path.clone().unwrap_or_else(|| fail("finalize needs --box".into()));
            let text = fs::read_to_string(&path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
            let mut boxes: BTreeMap<u64, (i64, i64)> = BTreeMap::new();
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() != 3 {
                    fail(format!("bad box line: '{line}'"));
                }
                let (lo, hi) = (parse_int(f[1], "lo"), parse_int(f[2], "hi"));
                if !validate_route_box(&cfg, lo, hi) {
                    fail(format!("invalid box (Spec.V2.RouteBox): '{line}'"));
                }
                boxes.insert(parse_route(f[0]), (lo, hi));
            }
            let mut merged: BTreeMap<u64, RoutePartial> = BTreeMap::new();
            for_each_group(|route, rows| {
                if !boxes.contains_key(&route) {
                    fail(format!("route {route} has trips but no box"));
                }
                merged.insert(route, merge_group(&cfg, &rows));
            });
            for (route, (lo, hi)) in &boxes {
                let p = merged.get(route).copied().unwrap_or(RoutePartial { count: 0, total: 0 });
                writeln!(out, "{route}\t{}\t{}", p.count, finalize_route(*lo, *hi, p)).unwrap();
            }
        }
        other => fail(format!("unknown mode {other}")),
    }
    out.flush().unwrap();
}
