mod apply;
mod fixture;
mod op;
mod verify;

use std::path::Path;

use ahash::{AHashMap, AHashSet};
use indicatif::{ProgressBar, ProgressStyle};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use segment::types::{Payload, PointIdType, VectorNameBuf};
use sparse::common::sparse_vector::SparseVector;

use crate::shards::shard::PeerId;

const PEER_ID: PeerId = 1;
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

/// Soak entrypoint — drives `op_num` randomized operations against a fresh collection,
/// continuously verifying it against an in-memory model. Reproducible for a given `seed`.
///
/// Storage is rooted at `storage_path` (created if missing). Collection and snapshot data
/// persist past the run for post-mortem inspection — subsequent runs refuse to start until
/// the path is cleared.
pub async fn run(seed: u64, op_num: usize, shard_count: u32, id_pool: u64, storage_path: &Path) {
    let (collection_dir, snapshots_dir, collection) =
        fixture::fixture(shard_count, storage_path).await;
    let mut model: Model = AHashMap::new();
    let mut active_names: AHashSet<VectorNameBuf> =
        INITIAL_ACTIVE.iter().map(|s| s.to_string()).collect();
    let rng = &mut SmallRng::seed_from_u64(seed);

    let bar = ProgressBar::new(op_num as u64);
    bar.set_style(
        ProgressStyle::default_bar()
            .template("[{elapsed_precise}] {wide_bar} {pos}/{len} (eta:{eta})")
            .expect("Failed to create progress style"),
    );

    for i in 0..op_num {
        let op = op::Op::random(rng, &model, &active_names, id_pool);
        log::debug!("op:{i} {op:?}");
        apply::apply(&collection, &mut model, &mut active_names, &op).await;
        assert_eq!(
            verify::count_all(&collection).await,
            model.len(),
            "count mismatch at op:{i} after {op:?}",
        );
        bar.inc(1);
    }
    bar.finish();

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
