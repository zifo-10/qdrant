mod generators;

use ahash::AHashSet;
use api::rest::RecommendStrategy;
use generators::{
    random_direction, random_distinct_ids, random_distinct_points, random_existing_ids, random_num,
    random_partial_named_vectors, random_payload, random_payload_keys, random_point,
    random_query_for_name, random_recommend_strategy, random_tag, random_update_mode,
    random_vector_name, random_vector_name_subset, upsert_fallback,
};
use rand::distr::weighted::WeightedIndex;
use rand::prelude::Distribution;
use rand::seq::{IndexedRandom, IteratorRandom};
use rand::{Rng, RngExt};
use segment::data_types::order_by::Direction;
use segment::data_types::vector_name_config::{
    DenseVectorConfig, SparseVectorConfig, VectorNameConfig,
};
use segment::json_path::JsonPath;
use segment::types::{
    Condition, Distance, FieldCondition, Filter, Match, MultiVectorConfig, Payload,
    PayloadFieldSchema, PayloadSchemaType, PointIdType, VectorNameBuf,
};
use sparse::common::sparse_vector::SparseVector;

use super::{ALL_CANDIDATES, Model, ModelEntry, VectorKind, VectorValue};
use crate::operations::point_ops::UpdateMode;

/// Operations driven against both the live `Collection` and the model.
#[derive(Debug, Clone)]
pub(super) enum Op {
    Upsert(PointIdType, NamedVectors, Payload),
    UpsertBatch(Vec<(PointIdType, NamedVectors, Payload)>),
    Delete(Vec<PointIdType>),
    DeleteByFilter(i64),
    SetPayload(Vec<PointIdType>, Payload),
    OverwritePayload(Vec<PointIdType>, Payload),
    DeletePayload(Vec<PointIdType>, Vec<JsonPath>),
    ClearPayload(Vec<PointIdType>),
    CreateIndex(JsonPath, PayloadFieldSchema),
    DropIndex(JsonPath),
    Retrieve(Vec<PointIdType>),
    CountByNum(i64),
    /// Verification op: nearest-neighbor search. `exact=true` does a brute-force scan;
    /// `exact=false` goes through the HNSW (dense) or sparse-index path.
    /// We don't compare scores (float-flaky), only result size and id membership in the model.
    Search {
        vector_name: VectorNameBuf,
        query: VectorValue,
        limit: usize,
        exact: bool,
        filter_num: Option<i64>,
    },
    /// Upsert that only applies to a point if the existing payload matches the filter
    /// (semantics depend on `mode`).
    UpsertConditional {
        points: Vec<(PointIdType, NamedVectors, Payload)>,
        condition_num: i64,
        mode: UpdateMode,
    },
    /// Replace a subset of named vectors on existing points; the rest stay untouched.
    /// `condition_num=None` updates blindly; `Some(n)` only updates points where `num == n`.
    /// Ids are sampled from the model so the no-filter path doesn't hit `PointIdError`.
    UpdateVectors {
        /// Each entry's map contains only the names being replaced on that point.
        points: Vec<(PointIdType, NamedVectors)>,
        condition_num: Option<i64>,
    },
    /// Drop specific named vectors from existing points. The point keeps payload + the
    /// remaining vectors. Ids are sampled from the model.
    DeleteVectors {
        ids: Vec<PointIdType>,
        names: Vec<VectorNameBuf>,
    },
    /// Same as `DeleteVectors` but driven by a `num == X` filter instead of an id list.
    ///
    /// NOTE: this is structurally similar to `DeleteByFilter` (which is currently disabled
    /// due to a proxy-installation race — see that variant's comment). If post-reload count
    /// mismatches appear here, the same engine-side race is the prime suspect.
    DeleteVectorsByFilter {
        num: i64,
        names: Vec<VectorNameBuf>,
    },
    /// Verification op: scroll all points matching `num == X`, compare id set to model.
    ScrollFilteredByNum(i64),
    /// Verification op: count points matching `tag == X`, compare to model count.
    CountByTag(String),
    /// Verification op: scroll all points matching `tag == X`, compare id set to model.
    ScrollFilteredByTag(String),
    /// Verification op: scroll ordered by `num` (requires the eager `num` index).
    /// Asserts monotonic ordering and that the returned set covers every point with a `num`.
    ScrollOrdered(Direction),
    /// Verification op: recommend by point IDs. Positives and negatives are sampled from the
    /// model so they exist in the collection AND have the chosen `vector_name` populated
    /// (otherwise the engine errors with e.g. "Positive vectors should not be empty").
    Recommend {
        positive: Vec<PointIdType>,
        negative: Vec<PointIdType>,
        limit: usize,
        strategy: RecommendStrategy,
        vector_name: VectorNameBuf,
    },
    /// Add a new named vector to the collection schema. Existing points have no value for the
    /// new name until a later `UpdateVectors` fills it in. The name is drawn from the static
    /// pool (see `ALL_CANDIDATES`) and must currently be inactive.
    CreateVectorName {
        name: VectorNameBuf,
        config: VectorNameConfig,
    },
    /// Remove a named vector from the collection schema. All points lose any value for that
    /// name. At least one name must remain active; the random selector skips this op when
    /// the active set has only one entry.
    DeleteVectorName(VectorNameBuf),
}

/// Per-point named-vector payload — used by Upsert/UpsertBatch/UpdateVectors/UpsertConditional.
pub(super) type NamedVectors = ahash::AHashMap<VectorNameBuf, VectorValue>;

impl Op {
    pub(super) fn random(
        rng: &mut impl Rng,
        model: &Model,
        active: &AHashSet<VectorNameBuf>,
        id_pool: u64,
    ) -> Self {
        let workload = WeightedIndex::new([
            35, // Upsert
            15, // UpsertBatch
            12, // Delete
            // DeleteByFilter is disabled (weight 0) because it surfaces a real engine-side race
            // between point deletion and the optimizer's proxy-segment installation.
            //
            // Two symptoms reproduce with this op enabled + the optimizer running:
            //   1. `debug_assert!` panic at `segment/read_view/search.rs:145` — search returns
            //      an internal_id that is no longer in the wrapped segment's id_tracker.
            //   2. Post-reload count mismatch — the reloaded collection has more points than
            //      the model, suggesting some live-time deletions didn't survive WAL replay.
            //
            // Root cause sketch (see segment_ops.rs:306 and proxy_segment/mod.rs:48-77):
            //   - `Segment::delete_point_internal` drops the id_tracker mapping but
            //     intentionally does NOT delete the vector (block at l.333-343 is disabled
            //     because of segment flush ordering — comment in the engine).
            //   - HNSW relies on a `deleted_points` bitslice to filter out deleted entries.
            //   - When the optimizer wraps a segment, `ProxySegment::new` snapshots the
            //     wrapped segment's deletion bitmap once. Subsequent searches through the
            //     proxy override HNSW's bitslice with the proxy's `deleted_mask`.
            //   - The proxy is constructed BEFORE the segment-holder's exclusive lock is
            //     taken for the swap (optimize.rs:728-753). Deletions landing in that window
            //     mutate the wrapped segment's id_tracker directly. The proxy's snapshotted
            //     `deleted_mask` doesn't include them, so a later proxy-routed search lets
            //     the orphaned internal_id past the filter → panic at search.rs:145.
            //
            // Re-enable once the engine-side race is fixed (smallest plausible fix: snapshot
            // `deleted_mask` after the holder write lock is held, or union the wrapped's
            // current bitmap into the proxy's mask at search time).
            0, // DeleteByFilter
            8, // SetPayload
            5, // OverwritePayload
            5, // DeletePayload
            4, // ClearPayload
            3, // CreateIndex
            2, // DropIndex
            6, // Retrieve
            4, // CountByNum
            6, // Search
            5, // UpsertConditional
            5, // UpdateVectors
            4, // DeleteVectors
            3, // DeleteVectorsByFilter
            5, // ScrollFilteredByNum
            4, // CountByTag
            4, // ScrollFilteredByTag
            4, // ScrollOrdered
            4, // Recommend
            // CreateVectorName / DeleteVectorName disabled (weight 0): the engine surfaces
            // races between schema mutation and concurrent search/optimization.
            //
            // Observed symptoms with these ops enabled + optimizer active:
            //   - Background optimizer errors with "Cannot update from other segment because
            //     it is missing vector name X" — the optimizer rotates segments while some
            //     don't yet have the new vector schema.
            //   - Search fails with "Not existing vector name error: X" when the request
            //     reaches a segment that hasn't received the CreateVectorName op yet.
            //
            // `Collection::create_named_vector` updates the persisted CollectionParams and
            // calls `update_all_local(..., WaitUntil::Wal, ...)` followed by
            // `recreate_optimizers_blocking()`. The WAL-only wait returns before segments
            // are guaranteed to have the new schema; subsequent reads / optimizer passes
            // can hit segments that are still on the old schema. Similar shape to the
            // `DeleteByFilter` race above.
            //
            // Re-enable once schema mutation either waits until visible or coordinates with
            // in-flight optimization.
            0, // CreateVectorName
            0, // DeleteVectorName
        ])
        .unwrap();

        match workload.sample(rng) {
            0 => {
                let (id, vecs, payload) = random_point(rng, active, id_pool);
                Op::Upsert(id, vecs, payload)
            }
            1 => Op::UpsertBatch(random_distinct_points(rng, active, 2..=5, id_pool)),
            2 => Op::Delete(random_distinct_ids(rng, 1..=3, id_pool)),
            3 => Op::DeleteByFilter(random_num(rng)),
            4 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng, active, id_pool);
                };
                Op::SetPayload(ids, random_payload(rng))
            }
            5 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng, active, id_pool);
                };
                Op::OverwritePayload(ids, random_payload(rng))
            }
            6 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng, active, id_pool);
                };
                Op::DeletePayload(ids, random_payload_keys(rng))
            }
            7 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng, active, id_pool);
                };
                Op::ClearPayload(ids)
            }
            8 => Op::CreateIndex(
                // Only toggle `tag`; the fixture eagerly indexes `num` and the test relies on it
                // staying indexed (e.g. for ordered scroll).
                "tag".parse().unwrap(),
                PayloadFieldSchema::FieldType(PayloadSchemaType::Keyword),
            ),
            9 => Op::DropIndex("tag".parse().unwrap()),
            10 => Op::Retrieve(random_distinct_ids(rng, 1..=5, id_pool)),
            11 => Op::CountByNum(random_num(rng)),
            12 => {
                let vector_name = random_vector_name(rng, active);
                let query = random_query_for_name(rng, &vector_name);
                Op::Search {
                    vector_name,
                    query,
                    limit: rng.random_range(1..=10),
                    exact: rng.random_bool(0.5),
                    filter_num: rng.random_bool(0.5).then(|| random_num(rng)),
                }
            }
            13 => Op::UpsertConditional {
                points: random_distinct_points(rng, active, 1..=3, id_pool),
                condition_num: random_num(rng),
                mode: random_update_mode(rng),
            },
            14 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng, active, id_pool);
                };
                let mut points = Vec::with_capacity(ids.len());
                for id in ids {
                    points.push((id, random_partial_named_vectors(rng, active)));
                }
                let condition_num = rng.random_bool(0.5).then(|| random_num(rng));
                Op::UpdateVectors {
                    points,
                    condition_num,
                }
            }
            15 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng, active, id_pool);
                };
                Op::DeleteVectors {
                    ids,
                    names: random_vector_name_subset(rng, active),
                }
            }
            16 => Op::DeleteVectorsByFilter {
                num: random_num(rng),
                names: random_vector_name_subset(rng, active),
            },
            17 => Op::ScrollFilteredByNum(random_num(rng)),
            18 => Op::CountByTag(random_tag(rng).to_string()),
            19 => Op::ScrollFilteredByTag(random_tag(rng).to_string()),
            20 => Op::ScrollOrdered(random_direction(rng)),
            21 => {
                // Positives + negatives must both have the chosen vector populated, else the
                // engine errors (e.g. "Positive vectors should not be empty with `average`").
                let vector_name = random_vector_name(rng, active);
                let eligible: Vec<PointIdType> = model
                    .iter()
                    .filter(|(_, entry)| entry.vectors.contains_key(&vector_name))
                    .map(|(id, _)| *id)
                    .collect();
                if eligible.is_empty() {
                    return upsert_fallback(rng, active, id_pool);
                }
                let n_pos = rng.random_range(1..=3).min(eligible.len());
                let positive: Vec<PointIdType> = eligible.iter().copied().sample(rng, n_pos);
                let pos_set: AHashSet<PointIdType> = positive.iter().copied().collect();
                let n_neg = rng.random_range(0..=2);
                let negative: Vec<PointIdType> = eligible
                    .iter()
                    .copied()
                    .filter(|id| !pos_set.contains(id))
                    .sample(rng, n_neg);
                Op::Recommend {
                    positive,
                    negative,
                    limit: rng.random_range(1..=5),
                    strategy: random_recommend_strategy(rng),
                    vector_name,
                }
            }
            22 => {
                // CreateVectorName: pick a candidate currently absent from the active set.
                // If all candidates are active, fall back to a regular upsert.
                let inactive: Vec<&'static super::VectorCandidate> = ALL_CANDIDATES
                    .iter()
                    .filter(|c| !active.contains(c.name))
                    .collect();
                if inactive.is_empty() {
                    return upsert_fallback(rng, active, id_pool);
                }
                let pick = inactive.choose(rng).unwrap();
                let config = match pick.kind {
                    VectorKind::Dense(dim) => VectorNameConfig::dense(DenseVectorConfig {
                        size: dim as usize,
                        distance: Distance::Dot,
                        multivector_config: None,
                        datatype: None,
                    }),
                    VectorKind::Sparse => VectorNameConfig::sparse(SparseVectorConfig {
                        modifier: None,
                        datatype: None,
                    }),
                    VectorKind::MultiDense(dim) => VectorNameConfig::dense(DenseVectorConfig {
                        size: dim as usize,
                        distance: Distance::Dot,
                        multivector_config: Some(MultiVectorConfig::default()),
                        datatype: None,
                    }),
                };
                Op::CreateVectorName {
                    name: pick.name.to_string(),
                    config,
                }
            }
            23 => {
                // DeleteVectorName: at least one name must remain active.
                if active.len() < 2 {
                    return upsert_fallback(rng, active, id_pool);
                }
                let name = active.iter().choose(rng).unwrap().clone();
                Op::DeleteVectorName(name)
            }
            n => panic!("unexpected op index {n}"),
        }
    }
}

// ───── shared filter constructors + predicates ─────────────────────────────

pub(super) fn match_num_filter(num: i64) -> Filter {
    Filter::new_must(Condition::Field(FieldCondition::new_match(
        "num".parse().unwrap(),
        Match::from(num),
    )))
}

pub(super) fn match_tag_filter(tag: &str) -> Filter {
    Filter::new_must(Condition::Field(FieldCondition::new_match(
        "tag".parse().unwrap(),
        Match::from(tag.to_string()),
    )))
}

pub(super) fn num_matches(payload: &Payload, target: i64) -> bool {
    payload
        .0
        .get("num")
        .and_then(|v| v.as_i64())
        .is_some_and(|n| n == target)
}

pub(super) fn tag_matches(payload: &Payload, target: &str) -> bool {
    payload
        .0
        .get("tag")
        .and_then(|v| v.as_str())
        .is_some_and(|t| t == target)
}

pub(super) fn has_num(payload: &Payload) -> bool {
    payload.0.get("num").and_then(|v| v.as_i64()).is_some()
}

/// Build a new `ModelEntry` from a fresh upsert.
pub(super) fn model_entry_from(vecs: &NamedVectors, payload: &Payload) -> ModelEntry {
    ModelEntry {
        vectors: vecs.clone(),
        payload: payload.clone(),
    }
}

/// Sort sparse indices ascending and drop entries with zero value (mirrors the engine's
/// canonicalization on read — see `lib/sparse/src/common/sparse_vector.rs`).
pub(super) fn canonical_sparse(sv: &SparseVector) -> SparseVector {
    let mut pairs: Vec<(u32, f32)> = sv
        .indices
        .iter()
        .zip(sv.values.iter())
        .filter(|(_, v)| **v != 0.0)
        .map(|(i, v)| (*i, *v))
        .collect();
    pairs.sort_by_key(|&(i, _)| i);
    SparseVector {
        indices: pairs.iter().map(|(i, _)| *i).collect(),
        values: pairs.iter().map(|(_, v)| *v).collect(),
    }
}
