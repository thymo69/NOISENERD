//! Check the Rust HTDemucs pipeline against PyTorch test vectors.
//! Usage: sepcheck <htdemucs.onnx> <testvec.npz>
use ndarray::{ArrayD, IxDyn};
#[allow(unused_imports)]
use ndarray::Axis;
use ndarray_npy::NpzReader;
use noisenerd::separate::{SEGMENT, Separator};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let t0 = std::time::Instant::now();
    let sep = Separator::load(std::path::Path::new(&args[1]))?;
    println!("load {:.1}s", t0.elapsed().as_secs_f32());
    let mut npz = NpzReader::new(std::fs::File::open(&args[2])?)?;
    let mix: ArrayD<f32> = npz.by_name("mix")?;
    let full: ArrayD<f32> = npz.by_name("full")?;
    let flat: Vec<f32> = mix.iter().copied().collect();
    let l: Vec<f32> = flat[..SEGMENT].to_vec();
    let r: Vec<f32> = flat[SEGMENT..].to_vec();
    let t1 = std::time::Instant::now();
    let out = sep.run_segment(&l, &r)?;
    println!("segment {:.1}s", t1.elapsed().as_secs_f32());
    let full = full.into_shape_with_order(IxDyn(&[4, 2, SEGMENT]))?;
    let mut worst = 0f32;
    let mut peak = 0f32;
    for s in 0..4 {
        for c in 0..2 {
            for i in 0..SEGMENT {
                let a = full[[s, c, i]];
                worst = worst.max((a - out[s][c][i]).abs());
                peak = peak.max(a.abs());
            }
        }
    }
    println!("max abs diff {worst:e} (peak {peak:e})");
    Ok(())
}
