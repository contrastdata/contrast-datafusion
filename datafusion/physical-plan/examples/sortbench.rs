//! Prototype timings: SortExec against a sort of packed keys.
use std::sync::Arc;
use std::time::Instant;

use arrow::array::*;
use arrow::compute::interleave;
use arrow::datatypes::*;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::test::TestMemoryExec;
use datafusion_physical_plan::{ExecutionPlan, collect_partitioned};

fn rnd(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn cpu() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let f: Vec<&str> = s.rsplit(')').next().unwrap().split_whitespace().collect();
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

fn data(shape: &str, rows: usize, seed: u64) -> Vec<RecordBatch> {
    let mut x = seed * 7919 + 88172645463325252;
    let mut out = vec![];
    let mut left = rows;
    while left > 0 {
        let n = left.min(8192);
        left -= n;
        let ints = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(Int64Array::from_iter_values((0..n).map(|_| (rnd(x) % m) as i64))) };
        let dates = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(Date32Array::from_iter_values((0..n).map(|_| 11000 + (rnd(x) % m) as i32))) };
        let decs = |x: &mut u64| -> ArrayRef { Arc::new(Decimal128Array::from_iter_values((0..n).map(|_| (rnd(x) % 1000000) as i128)).with_precision_and_scale(27, 2).unwrap()) };
        let strs = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(StringViewArray::from_iter_values((0..n).map(|_| format!("some category name {}", rnd(x) % m)))) };
        let c: Vec<(&str, ArrayRef)> = match shape {
            "q51" => vec![("a", ints(&mut x, 102000)), ("b", dates(&mut x, 365)), ("p", decs(&mut x)), ("q", decs(&mut x))],
            "int" => vec![("a", ints(&mut x, u64::MAX >> 1)), ("p", decs(&mut x)), ("q", decs(&mut x))],
            "ints" => vec![("a", ints(&mut x, 1000)), ("b", ints(&mut x, u64::MAX >> 1)), ("p", decs(&mut x))],
            "small" => vec![("a", ints(&mut x, 5000)), ("p", ints(&mut x, 1 << 40))],
            "wide" => vec![("a", ints(&mut x, 102000)), ("b", dates(&mut x, 365)), ("p", decs(&mut x)), ("q", decs(&mut x)), ("r", strs(&mut x, 1 << 30)), ("s", strs(&mut x, 1000)), ("t", ints(&mut x, 1 << 40)), ("u", ints(&mut x, 1 << 40))],
            _ => panic!(),
        };
        out.push(RecordBatch::try_from_iter(c).unwrap());
    }
    out
}

fn keys(shape: &str) -> Vec<&'static str> {
    match shape { "q51" | "ints" | "wide" => vec!["a", "b"], _ => vec!["a"] }
}

fn as_u64(a: &ArrayRef) -> Vec<u64> {
    match a.data_type() {
        DataType::Int64 => a.as_primitive::<Int64Type>().values().iter().map(|v| (*v as u64) ^ (1 << 63)).collect(),
        DataType::Date32 => a.as_primitive::<Date32Type>().values().iter().map(|v| (*v as i64 as u64) ^ (1 << 63)).collect(),
        _ => panic!(),
    }
}

/// LSD radix sort of the bits [from, to) of `v`
fn radix(v: &mut Vec<u64>, from: u32, to: u32) {
    let mut tmp = vec![0u64; v.len()];
    let bits = to - from;
    let passes = bits.div_ceil(11).max(1);
    let d = bits.div_ceil(passes);
    let mask = (1u64 << d) - 1;
    let mut hist = vec![vec![0u32; 1 << d]; passes as usize];
    for &k in v.iter() {
        for (p, h) in hist.iter_mut().enumerate() { h[((k >> (from + p as u32 * d)) & mask) as usize] += 1; }
    }
    for (p, h) in hist.iter_mut().enumerate() {
        let mut s = 0;
        for c in h.iter_mut() { let n = *c; *c = s; s += n; }
        let sh = from + p as u32 * d;
        for &k in v.iter() { let b = ((k >> sh) & mask) as usize; tmp[h[b] as usize] = k; h[b] += 1; }
        std::mem::swap(v, &mut tmp);
    }
}

fn packed(shape: &str, batches: &[RecordBatch]) -> (usize, [f64; 4]) {
    let t = Instant::now();
    let ks = keys(shape);
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let cols: Vec<Vec<Vec<u64>>> = ks.iter().map(|k| batches.iter().map(|b| as_u64(b.column_by_name(k).unwrap())).collect()).collect();
    let mut total = 0;
    let ranges: Vec<(u64, u32)> = cols.iter().map(|c| {
        let lo = c.iter().flatten().min().copied().unwrap();
        let hi = c.iter().flatten().max().copied().unwrap();
        let bits = 64 - (hi - lo).leading_zeros(); total += bits; (lo, bits)
    }).collect();
    let row_bits = 64 - (rows as u64).leading_zeros();
    let t1 = t.elapsed().as_secs_f64() * 1e3;
    let order: Vec<u32> = if total + row_bits <= 64 {
        let mut v = Vec::with_capacity(rows);
        let mut row = 0u64;
        for b in 0..batches.len() {
            for r in 0..cols[0][b].len() {
                let mut k = 0u64;
                for (c, (lo, bits)) in cols.iter().zip(&ranges) { k = (k << bits) | (c[b][r] - lo); }
                v.push((k << row_bits) | row); row += 1;
            }
        }
        radix(&mut v, row_bits, row_bits + total);
        v.into_iter().map(|k| (k & ((1 << row_bits) - 1)) as u32).collect()
    } else {
        let mut v: Vec<(u128, u32)> = Vec::with_capacity(rows);
        for b in 0..batches.len() {
            for r in 0..cols[0][b].len() {
                let mut k = 0u128;
                for (c, (lo, bits)) in cols.iter().zip(&ranges) { k = (k << bits) | (c[b][r] - lo) as u128; }
                v.push((k, v.len() as u32));
            }
        }
        v.sort_unstable();
        v.into_iter().map(|k| k.1).collect()
    };
    let t2 = t.elapsed().as_secs_f64() * 1e3;
    let idx: Vec<(usize, usize)> = order.iter().map(|&r| (r as usize / 8192, r as usize % 8192)).collect();
    let mut out = 0;
    for c in 0..batches[0].num_columns() {
        let arrays: Vec<&dyn Array> = batches.iter().map(|b| b.column(c).as_ref()).collect();
        for i in idx.chunks(8192) { out += interleave(&arrays, i).unwrap().len(); }
    }
    let t3 = t.elapsed().as_secs_f64() * 1e3;
    (out, [t1, t2 - t1, t3 - t2, t3])
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads: usize = a[1].parse().unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(threads).enable_all().build().unwrap();
    for spec in &a[2..] {
        let (shape, rows) = spec.split_once(':').unwrap();
        let rows: usize = rows.parse().unwrap();
        let parts: Vec<Vec<RecordBatch>> = (0..2).map(|p| data(shape, rows, p + 1)).collect();
        let schema = parts[0][0].schema();
        let (mut ex, mut pk) = (vec![], vec![]);
        for _ in 0..5 {
            let ord: Vec<PhysicalSortExpr> = keys(shape).iter().map(|k| PhysicalSortExpr::new_default(col(k, &schema).unwrap())).collect();
            let input = TestMemoryExec::try_new_exec(&parts, Arc::clone(&schema), None).unwrap();
            let plan: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(datafusion_physical_expr_common::sort_expr::LexOrdering::new(ord).unwrap(), input).with_preserve_partitioning(true));
            let (c, t) = (cpu(), Instant::now());
            let out = rt.block_on(async { collect_partitioned(plan, Arc::new(TaskContext::default())).await }).unwrap();
            let w = t.elapsed().as_secs_f64() * 1e3;
            let n: usize = out.iter().flatten().map(|b| b.num_rows()).sum();
            assert_eq!(n, rows * 2);
            ex.push((w, (cpu() - c) * 1e3));
            drop(out);
            pk.push(packed(shape, &parts[0]).1);
        }
        ex.sort_by(|a, b| a.partial_cmp(b).unwrap());
        pk.sort_by(|a, b| a[3].partial_cmp(&b[3]).unwrap());
        let per = |ms: f64, n: usize| ms * 1e6 / n as f64;
        println!("{spec}: SortExec wall {:.0} ms cpu {:.0} ms = {:.0} ns/row cpu | packed one partition one thread {:.0} ms = {:.0} ns/row (range {:.0}, sort {:.0}, gather {:.0})", ex[2].0, ex[2].1, per(ex[2].1, rows * 2), pk[2][3], per(pk[2][3], rows), per(pk[2][0], rows), per(pk[2][1], rows), per(pk[2][2], rows));
    }
}
