mod apply;
mod fixture;
mod op;
mod verify;

use ahash::{AHashMap, AHashSet};
use segment::types::{Payload, PointIdType, VectorNameBuf};
use sparse::common::sparse_vector::SparseVector;

use crate::shards::shard::PeerId;

const PEER_ID: PeerId = 1;
const SHARD_COUNT: u32 = 3;
const ID_POOL: u64 = 500;
const N_OPS: usize = 10000;
const COLLECTION_NAME: &str = "test";

/// Static metadata for every vector name the test might ever activate. Four names start
/// active in the fixture; the remaining two are exclusively reachable through
/// `Op::CreateVectorName`.
pub(super) const ALL_CANDIDATES: &[VectorCandidate] = &[
    VectorCandidate {
        name: "a",
        kind: VectorKind::Dense(4),
    },
    VectorCandidate {
        name: "b",
        kind: VectorKind::Dense(6),
    },
    VectorCandidate {
        name: "c",
        kind: VectorKind::Dense(5),
    },
    VectorCandidate {
        name: "s",
        kind: VectorKind::Sparse,
    },
    VectorCandidate {
        name: "u",
        kind: VectorKind::Sparse,
    },
    VectorCandidate {
        name: "m",
        kind: VectorKind::MultiDense(4),
    },
];

/// Names present in the collection schema at fixture time.
pub(super) const INITIAL_ACTIVE: &[&str] = &["a", "b", "s", "m"];

pub(super) struct VectorCandidate {
    pub(super) name: &'static str,
    pub(super) kind: VectorKind,
}

#[derive(Copy, Clone, Debug)]
pub(super) enum VectorKind {
    Dense(u64),
    Sparse,
    /// ColBERT-style multi-vector: each point stores a matrix of `dim`-wide rows. Scoring
    /// uses MaxSim across query rows × stored rows.
    MultiDense(u64),
}

pub(super) fn kind_of(name: &str) -> VectorKind {
    ALL_CANDIDATES
        .iter()
        .find(|c| c.name == name)
        .map(|c| c.kind)
        .unwrap_or_else(|| panic!("unknown vector name: {name}"))
}

type Model = AHashMap<PointIdType, ModelEntry>;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ModelEntry {
    pub(super) vectors: AHashMap<VectorNameBuf, VectorValue>,
    pub(super) payload: Payload,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum VectorValue {
    Dense(Vec<f32>),
    /// Stored canonicalized: sorted by index, zero-valued entries dropped. The engine returns
    /// sparse vectors in this form, so storing them canonically makes round-trip equality work.
    Sparse(SparseVector),
    /// ColBERT-style multi-vector: a matrix of rows, each of the configured dim.
    MultiDense(Vec<Vec<f32>>),
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(target_os = "windows", ignore = "too slow on Windows CI")]
async fn test_collection_behaves_like_hashmap() {
    let _ = env_logger::builder().is_test(true).try_init();

    let (collection_dir, snapshots_dir, collection) = fixture::fixture().await;
    let mut model: Model = AHashMap::new();
    let mut active_names: AHashSet<VectorNameBuf> =
        INITIAL_ACTIVE.iter().map(|s| s.to_string()).collect();
    let rng = &mut rand::make_rng::<rand::rngs::SmallRng>();

    for i in 0..N_OPS {
        let op = op::Op::random(rng, &model, &active_names);
        log::debug!("op:{i} {op:?}");
        apply::apply(&collection, &mut model, &mut active_names, &op).await;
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
