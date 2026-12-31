//! Timings of SortExec: sortbench LABEL THREADS SHAPE:ROWS:PARTITIONS..
use std::sync::Arc;
use std::time::Instant;

use arrow::array::*;
use arrow::datatypes::*;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::test::TestMemoryExec;
use datafusion_physical_plan::{ExecutionPlan, collect_partitioned, execute_stream_partitioned};
use futures::StreamExt;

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
    let mut done = 0;
    while done < rows {
        let n = (rows - done).min(8192);
        let ints = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(Int64Array::from_iter_values((0..n).map(|_| (rnd(x) % m) as i64))) };
        let nullable = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(Int64Array::from_iter((0..n).map(|_| { let v = rnd(x); (v % 10 != 0).then_some((v / 10 % m) as i64) }))) };
        let dates = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(Date32Array::from_iter_values((0..n).map(|_| 11000 + (rnd(x) % m) as i32))) };
        let decs = |x: &mut u64| -> ArrayRef { Arc::new(Decimal128Array::from_iter_values((0..n).map(|_| (rnd(x) % 1000000) as i128)).with_precision_and_scale(27, 2).unwrap()) };
        let strs = |x: &mut u64, m: u64| -> ArrayRef { Arc::new(StringViewArray::from_iter_values((0..n).map(|_| format!("some category name {}", rnd(x) % m)))) };
        let year: u64 = 365 * 86400 * 1_000_000;
        let c: Vec<(&str, ArrayRef)> = match shape {
            "q51" => vec![("a", ints(&mut x, 102000)), ("b", dates(&mut x, 365)), ("p", decs(&mut x)), ("q", decs(&mut x))],
            "nulls" => vec![("a", nullable(&mut x, 102000)), ("b", dates(&mut x, 365)), ("p", decs(&mut x)), ("q", decs(&mut x))],
            "full" => vec![("a", ints(&mut x, u64::MAX >> 1)), ("p", decs(&mut x)), ("q", decs(&mut x))],
            "time" => vec![("a", ints(&mut x, year)), ("p", decs(&mut x)), ("q", ints(&mut x, 1 << 40))],
            "usertime" => vec![("a", ints(&mut x, 100000)), ("b", ints(&mut x, year)), ("p", ints(&mut x, 1 << 40))],
            "float" => vec![("a", Arc::new(Float64Array::from_iter_values((0..n).map(|_| (rnd(&mut x) % 10_000_000) as f64 / 7.0))) as ArrayRef), ("p", ints(&mut x, 1 << 40))],
            "sorted" => vec![("a", Arc::new(Int64Array::from_iter_values((done..done + n).map(|v| v as i64 / 10))) as ArrayRef), ("p", decs(&mut x)), ("q", decs(&mut x))],
            "small" => vec![("a", ints(&mut x, 5000)), ("p", ints(&mut x, 1 << 40))],
            "unfit" => vec![("a", ints(&mut x, u64::MAX >> 1)), ("b", ints(&mut x, 1000)), ("p", decs(&mut x))],
            "wide" => vec![("a", ints(&mut x, 102000)), ("b", dates(&mut x, 365)), ("p", decs(&mut x)), ("q", decs(&mut x)), ("r", strs(&mut x, 1 << 30)), ("s", strs(&mut x, 1000)), ("t", ints(&mut x, 1 << 40)), ("u", ints(&mut x, 1 << 40))],
            _ => panic!(),
        };
        done += n;
        out.push(RecordBatch::try_from_iter(c).unwrap());
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads: usize = a[2].parse().unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(threads).enable_all().build().unwrap();
    for spec in &a[3..] {
        let f: Vec<&str> = spec.split(':').collect();
        let (rows, partitions): (usize, u64) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        let parts: Vec<Vec<RecordBatch>> = (0..partitions).map(|p| data(f[0], rows, p + 1)).collect();
        let schema = parts[0][0].schema();
        let mut runs = vec![];
        for _ in 0..if rows < 10_000 { 200 } else if rows > 10_000_000 { 3 } else { 7 } {
            let keys: &[&str] = if schema.index_of("b").is_ok() { &["a", "b"] } else { &["a"] };
            let order = keys.iter().map(|k| PhysicalSortExpr::new_default(col(k, &schema).unwrap()));
            let input = TestMemoryExec::try_new_exec(&parts, Arc::clone(&schema), None).unwrap();
            let plan: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(LexOrdering::new(order).unwrap(), input).with_preserve_partitioning(true));
            let (c, t) = (cpu(), Instant::now());
            // Consumes the output as an operator that keeps none of it
            let n: usize = rt.block_on(async {
                let streams = execute_stream_partitioned(plan, Arc::new(TaskContext::default())).unwrap();
                let tasks: Vec<_> = streams.into_iter().map(|mut s| tokio::spawn(async move { let mut n = 0; while let Some(b) = s.next().await { n += b.unwrap().num_rows(); } n })).collect();
                let mut n = 0;
                for t in tasks { n += t.await.unwrap(); }
                n
            });
            runs.push((t.elapsed().as_secs_f64() * 1e3, (cpu() - c) * 1e3));
            assert_eq!(n, rows * partitions as usize);
        }
        let total: f64 = runs.iter().map(|r| r.1).sum::<f64>() / runs.len() as f64;
        runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = (rows * partitions as usize) as f64;
        println!("RESULT {} {spec} wall {:.2} ms = {:.0} ns/row, cpu {:.0} ns/row", a[1], runs[runs.len() / 2].0, runs[runs.len() / 2].0 * 1e6 / n, total * 1e6 / n);
    }
    let _ = collect_partitioned;
}
