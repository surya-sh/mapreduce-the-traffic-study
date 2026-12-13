#![forbid(unsafe_code)]

/// Fixed-point REGD configuration matching `Spec.Config`.
#[derive(Clone, Copy)]
pub struct FxConfig {
    pub dim: usize,
    pub frac_bits: u32,
    pub time_bound: i64,
    pub theta_min_fx: i64,
    pub theta_max_fx: i64,
    pub eta_fx: i64,
    pub max_obs: usize,
}

/// Safe signed-64-bit margin `2^62` matching `Spec.coordBoundVal`.
pub const COORD_BOUND_VAL: i64 = 4_611_686_018_427_387_904;

/// Clamps `x` to `[lo, hi]` (requires `lo <= hi`).
pub fn clamp_i64(lo: i64, hi: i64, x: i64) -> i64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Computes `2^exp` for `exp <= 24` without bit-shift primitives.
pub fn pow2_i64(exp: u32) -> i64 {
    let mut acc: i64 = 1;
    let mut k: u32 = 0;
    while k < exp {
        acc *= 2;
        k += 1;
    }
    acc
}

/// Fixed-point scaling factor `2^frac_bits`.
pub fn scale_fx(frac_bits: u32) -> i64 {
    pow2_i64(frac_bits)
}

/// Observation upper bound in fixed-point units: `time_bound * scale`.
pub fn bound_fx(cfg: &FxConfig) -> i64 {
    cfg.time_bound * scale_fx(cfg.frac_bits)
}

/// Runtime check matching `Spec.checkConfig` / `Spec.Config.Valid`.
/// Individual range checks precede multiplications so intermediate products cannot overflow `i64`.
pub fn validate_config(cfg: &FxConfig) -> bool {
    if cfg.dim == 0 || cfg.dim > 64 {
        return false;
    }
    if cfg.frac_bits < 1 || cfg.frac_bits > 24 {
        return false;
    }
    if cfg.time_bound <= 0 || cfg.time_bound > 1024 {
        return false;
    }
    if cfg.max_obs == 0 || cfg.max_obs > 1_000_000 {
        return false;
    }
    let s = scale_fx(cfg.frac_bits);
    let b = cfg.time_bound * s;
    if cfg.theta_min_fx < 0 || cfg.theta_min_fx >= cfg.theta_max_fx || cfg.theta_max_fx > b {
        return false;
    }
    if cfg.eta_fx <= 0 || cfg.eta_fx > s {
        return false;
    }
    let max_obs_i64 = cfg.max_obs as i64;
    if max_obs_i64 * b >= COORD_BOUND_VAL {
        return false;
    }
    if s * b >= COORD_BOUND_VAL {
        return false;
    }
    true
}

/// Runtime check matching `Spec.StateValid` (no early returns inside loops).
pub fn validate_state(cfg: &FxConfig, theta: &[i64]) -> bool {
    if theta.len() != cfg.dim {
        false
    } else {
        let mut ok = true;
        let mut j: usize = 0;
        while j < theta.len() {
            let x = theta[j];
            if x < cfg.theta_min_fx || x > cfg.theta_max_fx {
                ok = false;
            }
            j += 1;
        }
        ok
    }
}

/// Runtime check matching `Spec.Round.Valid` on a flattened `n_obs * cfg.dim` observation slice.
pub fn validate_round(cfg: &FxConfig, obs: &[i64], n_obs: usize) -> bool {
    if n_obs == 0 || n_obs > cfg.max_obs {
        false
    } else if cfg.dim == 0 || cfg.dim > 64 {
        false
    } else if obs.len() != n_obs * cfg.dim {
        false
    } else {
        let mut ok = true;
        let mut idx: usize = 0;
        while idx < obs.len() {
            let x = obs[idx];
            if x < -COORD_BOUND_VAL || x > COORD_BOUND_VAL {
                ok = false;
            }
            idx += 1;
        }
        ok
    }
}

/// Computes the clipped empirical mean for coordinate `j` across `n_obs` flattened
/// `dim`-dimensional observations `obs` (`obs.len() == n_obs * dim`).
pub fn zhat_coord_fx(obs: &[i64], n_obs: usize, dim: usize, j: usize, bound_fx_val: i64) -> i64 {
    let mut acc: i64 = 0;
    let mut i: usize = 0;
    while i < n_obs {
        let idx = i * dim + j;
        let v = clamp_i64(0, bound_fx_val, obs[idx]);
        acc += v;
        i += 1;
    }
    acc / (n_obs as i64)
}

/// Computes the clipped empirical mean vector `zhat_fx` of length `dim`.
pub fn zhat_fx(obs: &[i64], n_obs: usize, dim: usize, bound_fx_val: i64) -> Vec<i64> {
    let mut out = Vec::with_capacity(dim);
    let mut j: usize = 0;
    while j < dim {
        let z = zhat_coord_fx(obs, n_obs, dim, j, bound_fx_val);
        out.push(z);
        j += 1;
    }
    out
}

/// Computes one coordinate of the fixed-point REGD update `stepFx`.
pub fn step_coord_fx(
    theta_j: i64,
    zhat_j: i64,
    scale: i64,
    eta_fx: i64,
    theta_min_fx: i64,
    theta_max_fx: i64,
) -> i64 {
    let one_minus_eta = scale - eta_fx;
    let num = one_minus_eta * theta_j + eta_fx * zhat_j;
    let raw = num / scale;
    clamp_i64(theta_min_fx, theta_max_fx, raw)
}

/// Full fixed-point REGD update step matching `Spec.stepFx`.
pub fn step_fx(cfg: &FxConfig, theta: &[i64], obs: &[i64], n_obs: usize) -> Vec<i64> {
    let s = scale_fx(cfg.frac_bits);
    let b = cfg.time_bound * s;
    let zhat = zhat_fx(obs, n_obs, cfg.dim, b);
    let mut out = Vec::with_capacity(cfg.dim);
    let mut j: usize = 0;
    while j < cfg.dim {
        let nxt = step_coord_fx(
            theta[j],
            zhat[j],
            s,
            cfg.eta_fx,
            cfg.theta_min_fx,
            cfg.theta_max_fx,
        );
        out.push(nxt);
        j += 1;
    }
    out
}

/// Pure integer conversion from quantized speed `speed_fx = round(mph * scale)`
/// to unit travel time in minutes per 10 miles (`600 * scale / mph`), clipped to `[0, bound_fx_val]`.
pub fn speed_to_travel_time_fx(speed_fx: i64, scale: i64, bound_fx_val: i64) -> i64 {
    if speed_fx <= 0 || scale <= 0 {
        bound_fx_val
    } else {
        let num = 600 * scale * scale;
        clamp_i64(0, bound_fx_val, num / speed_fx)
    }
}

/// Concatenates sharded flattened observation buffers into one round buffer.
pub fn aggregate_shards(shards: &[Vec<i64>]) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::new();
    let mut s: usize = 0;
    while s < shards.len() {
        let shard = &shards[s];
        let mut k: usize = 0;
        while k < shard.len() {
            out.push(shard[k]);
            k += 1;
        }
        s += 1;
    }
    out
}

/// Pure integer ASCII parser for signed `i64` tokens within `[-COORD_BOUND_VAL, COORD_BOUND_VAL]`.
pub fn parse_i64_bytes(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        None
    } else {
        let mut i: usize = 0;
        let mut neg = false;
        if bytes[0] == b'-' {
            neg = true;
            i = 1;
        } else if bytes[0] == b'+' {
            i = 1;
        }
        if i >= bytes.len() {
            None
        } else {
            let mut valid = true;
            let mut acc: i64 = 0;
            let limit_div10 = COORD_BOUND_VAL / 10;
            let limit_mod10 = COORD_BOUND_VAL % 10;
            while i < bytes.len() {
                if valid {
                    let b = bytes[i];
                    if b < b'0' || b > b'9' {
                        valid = false;
                    } else {
                        let d = (b - b'0') as i64;
                        if acc > limit_div10 || (acc == limit_div10 && d > limit_mod10) {
                            valid = false;
                        } else {
                            acc = acc * 10 + d;
                        }
                    }
                }
                i += 1;
            }
            if !valid {
                None
            } else if neg {
                Some(-acc)
            } else {
                Some(acc)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Version 2: one deployment's MapReduce reducer (`Spec.V2.Deployment`).
// ---------------------------------------------------------------------------

/// Reducer configuration matching `Spec.V2.RouteConfig`.
#[derive(Clone, Copy)]
pub struct RouteConfig {
    pub scale: i64,
    pub time_bound: i64,
    pub max_trips: u64,
}

/// Per-route state a map, combine or reduce task keeps, matching `Spec.V2.Partial`.
#[derive(Clone, Copy)]
pub struct RoutePartial {
    pub count: u64,
    pub total: i64,
}

/// Runtime check matching `Spec.V2.RouteConfig.Valid`. Range checks come first, so the
/// products below cannot overflow `i64`.
pub fn validate_route_config(cfg: &RouteConfig) -> bool {
    if cfg.scale <= 0 || cfg.scale > 1_000_000 {
        return false;
    }
    if cfg.time_bound <= 0 || cfg.time_bound > 100_000 {
        return false;
    }
    if cfg.max_trips == 0 || cfg.max_trips > 1_000_000_000 {
        return false;
    }
    let b = cfg.time_bound * cfg.scale;
    let max_trips_i64 = cfg.max_trips as i64;
    if max_trips_i64 * b >= COORD_BOUND_VAL {
        return false;
    }
    true
}

/// Runtime check matching `Spec.V2.RouteBox`.
pub fn validate_route_box(cfg: &RouteConfig, lo: i64, hi: i64) -> bool {
    let b = cfg.time_bound * cfg.scale;
    0 <= lo && lo <= hi && hi <= b
}

/// Runtime check that a partial read back from text could come from valid trips:
/// at most `max_trips` trips, and a total between 0 and `count * bound`.
pub fn validate_partial(cfg: &RouteConfig, p: RoutePartial) -> bool {
    if p.count > cfg.max_trips {
        false
    } else {
        let b = cfg.time_bound * cfg.scale;
        let n = p.count as i64;
        0 <= p.total && p.total <= n * b
    }
}

/// One task's pass over a route's trips: how many, and their total minutes clipped to
/// `[0, time_bound * scale]`. Requires `minutes.len() <= max_trips`.
pub fn route_partial(cfg: &RouteConfig, minutes: &[i64]) -> RoutePartial {
    let b = cfg.time_bound * cfg.scale;
    let mut total: i64 = 0;
    let mut i: usize = 0;
    while i < minutes.len() {
        total += clamp_i64(0, b, minutes[i]);
        i += 1;
    }
    RoutePartial {
        count: minutes.len() as u64,
        total,
    }
}

/// Adds two partials (a combiner, or a reducer adding what two tasks sent).
pub fn merge_partials(a: RoutePartial, b: RoutePartial) -> RoutePartial {
    RoutePartial {
        count: a.count + b.count,
        total: a.total + b.total,
    }
}

/// A route's estimate from its partial: the mean clamped to `[lo, hi]`, or `lo` (free flow)
/// when the route had no trips.
pub fn finalize_route(lo: i64, hi: i64, p: RoutePartial) -> i64 {
    if p.count == 0 {
        lo
    } else {
        let n = p.count as i64;
        clamp_i64(lo, hi, p.total / n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nysdot_cfg() -> FxConfig {
        FxConfig {
            dim: 4,
            frac_bits: 16,
            time_bound: 120,
            theta_min_fx: 5 * 65536,
            theta_max_fx: 60 * 65536,
            eta_fx: 32768,
            max_obs: 100_000,
        }
    }

    #[test]
    fn test_validation_and_step() {
        let cfg = nysdot_cfg();
        assert!(validate_config(&cfg));
        let theta = [20 * 65536, 20 * 65536, 20 * 65536, 20 * 65536];
        assert!(validate_state(&cfg, &theta));

        let obs = [
            1016000, 984350, 1263800, 1290730, 950000, 920000, 1180000, 1210000, 1080000,
            1050000, 1340000, 1370000,
        ];
        assert!(validate_round(&cfg, &obs, 3));

        let nxt = step_fx(&cfg, &theta, &obs, 3);
        assert!(validate_state(&cfg, &nxt));
        assert_eq!(nxt.len(), 4);

        let mut bad_cfg = cfg;
        bad_cfg.eta_fx = 0;
        assert!(!validate_config(&bad_cfg));
        assert!(!validate_round(&cfg, &obs, 0));
        assert!(!validate_state(&cfg, &[0, 0, 0, 0]));
    }

    #[test]
    fn test_shards_and_parser() {
        let shards = vec![vec![1, 2], vec![], vec![3, 4]];
        assert_eq!(aggregate_shards(&shards), vec![1, 2, 3, 4]);
        assert_eq!(parse_i64_bytes(b"-12345"), Some(-12345));
        assert_eq!(parse_i64_bytes(b"4611686018427387904"), Some(COORD_BOUND_VAL));
        assert_eq!(parse_i64_bytes(b"4611686018427387905"), None);
        assert_eq!(parse_i64_bytes(b""), None);
        assert_eq!(parse_i64_bytes(b"-"), None);
    }

    #[test]
    fn test_route_reducer() {
        let cfg = RouteConfig {
            scale: 1000,
            time_bound: 240,
            max_trips: 1_000_000_000,
        };
        assert!(validate_route_config(&cfg));
        assert!(validate_route_box(&cfg, 2500, 20000));
        let all = route_partial(&cfg, &[3125, 4870, 2999, -5, 300_000]);
        let a = route_partial(&cfg, &[3125, 4870]);
        let b = route_partial(&cfg, &[2999, -5, 300_000]);
        let m = merge_partials(b, a);
        assert_eq!((m.count, m.total), (all.count, all.total));
        assert_eq!((all.count, all.total), (5, 3125 + 4870 + 2999 + 0 + 240_000));
        assert!(validate_partial(&cfg, all));
        assert_eq!(finalize_route(2500, 20000, all), 20000);
        let few = route_partial(&cfg, &[3125, 4870, 2999]);
        assert_eq!(finalize_route(2500, 20000, few), (3125 + 4870 + 2999) / 3);
        assert_eq!(finalize_route(2500, 20000, route_partial(&cfg, &[])), 2500);
    }
}
