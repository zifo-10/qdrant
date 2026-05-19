use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ahash::AHashMap;
use common::budget::ResourceBudget;
use common::counter::hardware_accumulator::HwMeasurementAcc;
use segment::types::{Distance, MultiVectorConfig, PayloadFieldSchema, PayloadSchemaType};

use super::{COLLECTION_NAME, INITIAL_ACTIVE, PEER_ID, VectorKind, kind_of};
use crate::collection::{Collection, RequestShardTransfer};
use crate::config::{CollectionConfigInternal, CollectionParams, WalConfig};
use crate::operations::shared_storage_config::SharedStorageConfig;
use crate::operations::types::{SparseVectorParams, VectorsConfig};
use crate::operations::vector_params_builder::VectorParamsBuilder;
use crate::optimizers_builder::OptimizersConfig;
use crate::shards::channel_service::ChannelService;
use crate::shards::collection_shard_distribution::CollectionShardDistribution;
use crate::shards::replica_set::replica_set_state::ReplicaState;
use crate::shards::replica_set::{AbortShardTransfer, ChangePeerFromState};
use crate::shards::shard::{PeerId, ShardId};

/// Build a fresh soak collection rooted at `storage_path`. Creates `collection/` and
/// `snapshots/` subdirs; refuses to run if either already exists (so that post-mortem state
/// from a previous crashed run is not silently overwritten).
pub(super) async fn fixture(
    shard_count: u32,
    storage_path: &Path,
) -> (PathBuf, PathBuf, Collection) {
    let collection_dir = storage_path.join("collection");
    let snapshots_dir = storage_path.join("snapshots");
    for dir in [&collection_dir, &snapshots_dir] {
        if dir.exists() {
            panic!(
                "{} already exists — remove it (or pick a different --storage-path) before \
                 starting a new soak run",
                dir.display(),
            );
        }
        fs_err::create_dir_all(dir)
            .unwrap_or_else(|e| panic!("failed to create {}: {e:?}", dir.display()));
    }

    let wal_config = WalConfig {
        wal_capacity_mb: 1,
        wal_segments_ahead: 0,
        wal_retain_closed: 1,
    };

    // Build the initial vector schema from the candidate pool. The remaining (initially
    // inactive) candidates are reachable through `Op::CreateVectorName` later in the run.
    let mut dense_vectors = BTreeMap::new();
    let mut sparse_vectors = BTreeMap::new();
    for name in INITIAL_ACTIVE {
        match kind_of(name) {
            VectorKind::Dense(dim) => {
                dense_vectors.insert(
                    name.to_string(),
                    VectorParamsBuilder::new(dim, Distance::Dot).build(),
                );
            }
            VectorKind::Sparse => {
                sparse_vectors.insert(
                    name.to_string(),
                    SparseVectorParams {
                        index: None,
                        modifier: None,
                    },
                );
            }
            VectorKind::MultiDense(dim) => {
                // The builder has no `with_multivector_config`; set the field on the built
                // `VectorParams` directly to mark this dense slot as a ColBERT-style multi-vec.
                let mut params = VectorParamsBuilder::new(dim, Distance::Dot).build();
                params.multivector_config = Some(MultiVectorConfig::default());
                dense_vectors.insert(name.to_string(), params);
            }
        }
    }

    let collection_params = CollectionParams {
        vectors: VectorsConfig::Multi(dense_vectors),
        sparse_vectors: Some(sparse_vectors),
        shard_number: NonZeroU32::new(shard_count).unwrap(),
        replication_factor: NonZeroU32::new(1).unwrap(),
        write_consistency_factor: NonZeroU32::new(1).unwrap(),
        ..CollectionParams::empty()
    };

    // Aggressive optimizer config so segment optimizations fire during this test:
    // - `max_optimization_threads = None` because `OptimizersConfig::fixture()` sets `Some(0)`
    //   which disables optimization entirely.
    // - Small `max_segment_size` + tiny `indexing_threshold` force multiple small segments and
    //   trigger indexing on dim=4 vectors which would otherwise never reach the default 100MB.
    let optimizer_config = OptimizersConfig {
        deleted_threshold: 0.1,
        vacuum_min_vector_number: 100,
        default_segment_number: 2,
        max_segment_size: Some(1),
        #[expect(deprecated)]
        memmap_threshold: None,
        indexing_threshold: Some(1),
        flush_interval_sec: 1,
        max_optimization_threads: None,
        prevent_unoptimized: None,
    };

    let config = CollectionConfigInternal {
        params: collection_params,
        optimizer_config,
        wal_config,
        hnsw_config: Default::default(),
        quantization_config: Default::default(),
        strict_mode_config: Default::default(),
        uuid: None,
        metadata: None,
    };

    let shards: AHashMap<ShardId, HashSet<PeerId>> = (0..shard_count)
        .map(|i| (i, HashSet::from([PEER_ID])))
        .collect();

    let collection = Collection::new(
        COLLECTION_NAME.to_string(),
        PEER_ID,
        &collection_dir,
        &snapshots_dir,
        &config,
        Arc::new(SharedStorageConfig::default()),
        CollectionShardDistribution { shards },
        None,
        ChannelService::default(),
        dummy_on_replica_failure(),
        dummy_request_shard_transfer(),
        dummy_abort_shard_transfer(),
        None,
        None,
        ResourceBudget::default(),
        None,
    )
    .await
    .unwrap();

    for shard_id in 0..shard_count {
        collection
            .set_shard_replica_state(shard_id, PEER_ID, ReplicaState::Active, None)
            .await
            .expect("failed to activate shard");
    }

    // Eagerly index all "always-on" payload fields so filter ops run through the index path.
    // `tag` is left out — the test toggles it via Op::CreateIndex / Op::DropIndex.
    let eager_indices: &[(&str, PayloadSchemaType)] = &[
        ("num", PayloadSchemaType::Integer),
        ("f", PayloadSchemaType::Float),
        ("b", PayloadSchemaType::Bool),
        ("d", PayloadSchemaType::Datetime),
        ("g", PayloadSchemaType::Geo),
        ("t", PayloadSchemaType::Text),
    ];
    for (field, schema) in eager_indices {
        collection
            .create_payload_index_with_wait(
                field.parse().unwrap(),
                PayloadFieldSchema::FieldType(*schema),
                true,
                HwMeasurementAcc::new(),
            )
            .await
            .unwrap_or_else(|e| panic!("failed to create eager `{field}` index: {e:?}"));
    }

    (collection_dir, snapshots_dir, collection)
}

pub(super) async fn reopen_collection(collection_dir: &Path, snapshots_dir: &Path) -> Collection {
    Collection::load(
        COLLECTION_NAME.to_string(),
        PEER_ID,
        collection_dir,
        snapshots_dir,
        Arc::new(SharedStorageConfig::default()),
        ChannelService::default(),
        dummy_on_replica_failure(),
        dummy_request_shard_transfer(),
        dummy_abort_shard_transfer(),
        None,
        None,
        ResourceBudget::default(),
        None,
    )
    .await
}

fn dummy_on_replica_failure() -> ChangePeerFromState {
    Arc::new(move |_peer_id, _shard_id, _from_state| {})
}

fn dummy_request_shard_transfer() -> RequestShardTransfer {
    Arc::new(move |_transfer| {})
}

fn dummy_abort_shard_transfer() -> AbortShardTransfer {
    Arc::new(|_transfer, _reason| {})
}
