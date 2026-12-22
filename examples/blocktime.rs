//! Slowest and typical time to process one block, which matters more than the average for live use.
//!
//!     cargo run --release --example blocktime [BLOCK]
use apollo_voice::dsp::ApolloProcessor;
use std::time::Instant;

fn main() {
    let block: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(64);
    let budget = block as f64 / 48_000.0 * 1e6;
    println!("block {block}: {budget:.0} us available");
    for (name, voice, noise) in [("silence", 0.0, 0.0), ("room tone", 0.0, 0.003), ("voice", 0.1, 0.003), ("loud noise", 0.0, 0.05)] {
        let mut dsp = ApolloProcessor::new(48_000.0);
        let (mut seed, mut n, mut times) = (1u32, 0u64, Vec::new());
        let mut out = vec![0.0f32; block];
        for _ in 0..(48_000 * 8 / block) {
            let input: Vec<f32> = (0..block)
                .map(|_| {
                    n += 1;
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let t = n as f32 / 48_000.0;
                    let phase = (t * 130.0).fract() * std::f32::consts::TAU;
                    let tone: f32 = (1..8).map(|h| (phase * h as f32).sin() / h as f32).sum();
                    voice * tone * (t * 9.0).sin().max(0.0) + noise * ((seed >> 8) as f32 / 8_388_608.0 - 1.0)
                })
                .collect();
            let start = Instant::now();
            dsp.process_mono(&input, &mut out);
            times.push(start.elapsed().as_secs_f64() * 1e6);
        }
        times.sort_by(f64::total_cmp);
        let q = |f: f64| times[((times.len() - 1) as f64 * f) as usize];
        println!("  {name:10}  median {:5.1} us   99.9% {:5.1} us   slowest {:5.1} us", q(0.5), q(0.999), q(1.0));
    }
}
