mod apply;
mod fixture;
mod op;
mod verify;

use ahash::AHashMap;
use segment::types::{Payload, PointIdType};

use crate::shards::shard::PeerId;

const DIM: u64 = 4;
const PEER_ID: PeerId = 1;
const SHARD_COUNT: u32 = 3;
const ID_POOL: u64 = 500;
const N_OPS: usize = 10000;
const COLLECTION_NAME: &str = "test";

type Model = AHashMap<PointIdType, (Vec<f32>, Payload)>;

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(target_os = "windows", ignore = "too slow on Windows CI")]
async fn test_collection_behaves_like_hashmap() {
    let _ = env_logger::builder().is_test(true).try_init();

    let (collection_dir, snapshots_dir, collection) = fixture::fixture().await;
    let mut model: Model = AHashMap::new();
    let rng = &mut rand::make_rng::<rand::rngs::SmallRng>();

    for i in 0..N_OPS {
        let op = op::Op::random(rng, &model);
        log::debug!("op:{i} {op:?}");
        apply::apply(&collection, &mut model, &op).await;
        assert_eq!(
            verify::count_all(&collection).await,
            model.len(),
            "count mismatch at op:{i} after {op:?}",
        );
    }

    log::debug!("all ops applied, verifying live collection against model");
    let live = verify::collect_model_from_collection(&collection).await;
    verify::assert_matches_model(&live, &model, "live");

    // Confirm the segment optimizer actually fired during the run.
    verify::wait_for_optimizer(&collection).await;

    // Close and reopen, then re-verify — mirrors gridstore tests.rs:488-516.
    collection.stop_gracefully().await;
    drop(collection);
    let collection = fixture::reopen_collection(&collection_dir, &snapshots_dir).await;

    assert_eq!(
        verify::count_all(&collection).await,
        model.len(),
        "count mismatch after reload",
    );
    let reloaded = verify::collect_model_from_collection(&collection).await;
    verify::assert_matches_model(&reloaded, &model, "reloaded");
}
