use std::path::PathBuf;

use clap::Parser;
use collection::profiling::interface::init_requests_profile_collector;
use common::flags::{FeatureFlags, init_feature_flags};
use common::mmap::MULTI_MMAP_SUPPORT_CHECK_RESULT;

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Long-running soak test: random ops against a Collection, verified live against an in-memory model"
)]
struct Args {
    /// RNG seed — same seed reproduces the exact op sequence.
    #[clap(long, default_value_t = 0)]
    seed: u64,

    /// Number of randomized operations to apply.
    #[clap(long, default_value_t = 10_000)]
    op_num: usize,

    /// Number of shards in the test collection.
    #[clap(long, default_value_t = 3)]
    shard_count: u32,

    /// Size of the point ID space (ids are drawn uniformly from 0..id_pool).
    #[clap(long, default_value_t = 500)]
    id_pool: u64,

    /// Where to write the collection + snapshots data. Persists after the run for
    /// post-mortem inspection; subsequent runs refuse to start until cleared.
    #[clap(long, default_value = "./storage-model")]
    storage_path: PathBuf,
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    env_logger::init();
    init_feature_flags(FeatureFlags::default());
    let _ = MULTI_MMAP_SUPPORT_CHECK_RESULT.set(true);
    init_requests_profile_collector(tokio::runtime::Handle::current());
    let args = Args::parse();
    println!(
        "model_soak: seed={} op_num={} shard_count={} id_pool={} storage_path={}",
        args.seed,
        args.op_num,
        args.shard_count,
        args.id_pool,
        args.storage_path.display(),
    );
    collection::model_soak::run(
        args.seed,
        args.op_num,
        args.shard_count,
        args.id_pool,
        &args.storage_path,
    )
    .await;
    println!("model_soak: ok");
}
