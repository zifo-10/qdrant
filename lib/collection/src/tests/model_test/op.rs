use ahash::AHashSet;
use api::rest::RecommendStrategy;
use rand::distr::weighted::WeightedIndex;
use rand::prelude::Distribution;
use rand::seq::{IndexedRandom, IteratorRandom};
use rand::{Rng, RngExt};
use segment::data_types::order_by::Direction;
use segment::json_path::JsonPath;
use segment::types::{
    Condition, ExtendedPointId, FieldCondition, Filter, Match, Payload, PayloadFieldSchema,
    PayloadSchemaType, PointIdType, VectorNameBuf,
};
use serde_json::{Map, Value};
use sparse::common::sparse_vector::SparseVector;

use super::{
    ID_POOL, Model, ModelEntry, SPARSE_NAME, VEC_A_DIM, VEC_A_NAME, VEC_B_DIM, VEC_B_NAME,
    VectorValue,
};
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
}

/// Per-point named-vector payload — used by Upsert/UpsertBatch/UpdateVectors/UpsertConditional.
pub(super) type NamedVectors = ahash::AHashMap<VectorNameBuf, VectorValue>;

impl Op {
    pub(super) fn random(rng: &mut impl Rng, model: &Model) -> Self {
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
        ])
        .unwrap();

        match workload.sample(rng) {
            0 => {
                let (id, vecs, payload) = random_point(rng);
                Op::Upsert(id, vecs, payload)
            }
            1 => Op::UpsertBatch(random_distinct_points(rng, 2..=5)),
            2 => Op::Delete(random_distinct_ids(rng, 1..=3)),
            3 => Op::DeleteByFilter(random_num(rng)),
            4 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng);
                };
                Op::SetPayload(ids, random_payload(rng))
            }
            5 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng);
                };
                Op::OverwritePayload(ids, random_payload(rng))
            }
            6 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng);
                };
                Op::DeletePayload(ids, random_payload_keys(rng))
            }
            7 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng);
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
            10 => Op::Retrieve(random_distinct_ids(rng, 1..=5)),
            11 => Op::CountByNum(random_num(rng)),
            12 => {
                let vector_name = random_vector_name(rng).to_string();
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
                points: random_distinct_points(rng, 1..=3),
                condition_num: random_num(rng),
                mode: random_update_mode(rng),
            },
            14 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng);
                };
                let mut points = Vec::with_capacity(ids.len());
                for id in ids {
                    points.push((id, random_partial_named_vectors(rng)));
                }
                let condition_num = rng.random_bool(0.5).then(|| random_num(rng));
                Op::UpdateVectors {
                    points,
                    condition_num,
                }
            }
            15 => {
                let Some(ids) = random_existing_ids(rng, model, 3) else {
                    return upsert_fallback(rng);
                };
                Op::DeleteVectors {
                    ids,
                    names: random_vector_name_subset(rng),
                }
            }
            16 => Op::DeleteVectorsByFilter {
                num: random_num(rng),
                names: random_vector_name_subset(rng),
            },
            17 => Op::ScrollFilteredByNum(random_num(rng)),
            18 => Op::CountByTag(random_tag(rng).to_string()),
            19 => Op::ScrollFilteredByTag(random_tag(rng).to_string()),
            20 => Op::ScrollOrdered(random_direction(rng)),
            21 => {
                // Positives + negatives must both have the chosen vector populated, else the
                // engine errors (e.g. "Positive vectors should not be empty with `average`").
                let vector_name = random_vector_name(rng).to_string();
                let eligible: Vec<PointIdType> = model
                    .iter()
                    .filter(|(_, entry)| entry.vectors.contains_key(&vector_name))
                    .map(|(id, _)| *id)
                    .collect();
                if eligible.is_empty() {
                    return upsert_fallback(rng);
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
            n => panic!("unexpected op index {n}"),
        }
    }
}

// ───── payload value pools ────────────────────────────────────────────────
//
// Each non-numeric field is sampled from a small discrete pool. Pools are kept small enough
// that filter ranges have plenty of "clearly in" and "clearly out" points to avoid floating-
// point boundary flakes between the engine and the model.

const TAGS: [&str; 3] = ["a", "b", "c"];
const FLOATS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
const DATETIMES: [&str; 5] = [
    "2023-01-15T00:00:00Z",
    "2023-04-15T00:00:00Z",
    "2023-07-15T00:00:00Z",
    "2023-10-15T00:00:00Z",
    "2023-12-31T00:00:00Z",
];
const TEXTS: [&str; 4] = [
    "alpha beta gamma",
    "alpha delta",
    "beta epsilon",
    "gamma delta zeta",
];
// Geo coords live in a small EU-shaped rectangle, snapped to 0.1 degree.
const GEO_LAT_LO: f64 = 40.0;
const GEO_LAT_HI: f64 = 50.0;
const GEO_LON_LO: f64 = -10.0;
const GEO_LON_HI: f64 = 10.0;

// Sparse vector generation parameters.
const SPARSE_DIM_SPACE: u32 = 32; // indices are drawn from 0..SPARSE_DIM_SPACE
const SPARSE_NNZ_MIN: usize = 1; // at least one nonzero so the engine has something to index
const SPARSE_NNZ_MAX: usize = 6;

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

fn random_tag(rng: &mut impl Rng) -> &'static str {
    TAGS.choose(rng).unwrap()
}

fn random_id(rng: &mut impl Rng) -> PointIdType {
    ExtendedPointId::NumId(rng.random_range(0..ID_POOL))
}

fn random_num(rng: &mut impl Rng) -> i64 {
    rng.random_range(0..100i64)
}

fn random_distinct_ids(
    rng: &mut impl Rng,
    range: std::ops::RangeInclusive<usize>,
) -> Vec<PointIdType> {
    let n = rng.random_range(range);
    let mut seen = AHashSet::new();
    let mut ids = Vec::with_capacity(n);
    while ids.len() < n {
        let id = random_id(rng);
        if seen.insert(id) {
            ids.push(id);
        }
    }
    ids
}

/// Sample up to `max` ids from the model. Returns `None` if the model is empty so the caller
/// can fall back to an Upsert (see `upsert_fallback`).
fn random_existing_ids(rng: &mut impl Rng, model: &Model, max: usize) -> Option<Vec<PointIdType>> {
    if model.is_empty() {
        return None;
    }
    let n = rng.random_range(1..=max).min(model.len());
    Some(model.keys().copied().sample(rng, n))
}

/// When an op needs existing ids but the model is empty, replace it with a simple Upsert so
/// the workload still makes progress.
fn upsert_fallback(rng: &mut impl Rng) -> Op {
    let (id, vecs, payload) = random_point(rng);
    Op::Upsert(id, vecs, payload)
}

fn random_payload_keys(rng: &mut impl Rng) -> Vec<JsonPath> {
    let all_keys = ["num", "tag", "f", "b", "d", "g", "t"];
    let mut keys: Vec<JsonPath> = all_keys
        .iter()
        .filter(|_| rng.random_bool(0.4))
        .map(|k| k.parse().unwrap())
        .collect();
    // Guarantee at least one key so DeletePayload always has work to do.
    if keys.is_empty() {
        let pick = all_keys.choose(rng).unwrap();
        keys.push(pick.parse().unwrap());
    }
    keys
}

// ───── vector generators ────────────────────────────────────────────────────

fn random_dense_vec(rng: &mut impl Rng, dim: u64) -> Vec<f32> {
    (0..dim).map(|_| rng.random_range(0.0..1.0)).collect()
}

fn random_sparse_vector(rng: &mut impl Rng) -> SparseVector {
    let nnz = rng.random_range(SPARSE_NNZ_MIN..=SPARSE_NNZ_MAX);
    let mut indices: Vec<u32> = (0..SPARSE_DIM_SPACE).sample(rng, nnz);
    indices.sort_unstable();
    // Use a small discrete value pool so values round-trip exactly (no FP equality risk).
    let values: Vec<f32> = (0..nnz)
        .map(|_| *[0.25_f32, 0.5, 0.75, 1.0].choose(rng).unwrap())
        .collect();
    canonical_sparse(&SparseVector { indices, values })
}

/// All three named vectors populated — used by initial Upsert/Batch/Conditional.
fn random_named_vectors(rng: &mut impl Rng) -> NamedVectors {
    let mut map = NamedVectors::default();
    map.insert(
        VEC_A_NAME.to_string(),
        VectorValue::Dense(random_dense_vec(rng, VEC_A_DIM)),
    );
    map.insert(
        VEC_B_NAME.to_string(),
        VectorValue::Dense(random_dense_vec(rng, VEC_B_DIM)),
    );
    map.insert(
        SPARSE_NAME.to_string(),
        VectorValue::Sparse(random_sparse_vector(rng)),
    );
    map
}

/// A partial named-vector map (1-2 of the 3 names) — used by UpdateVectors.
fn random_partial_named_vectors(rng: &mut impl Rng) -> NamedVectors {
    let names = random_vector_name_subset(rng);
    let mut map = NamedVectors::default();
    for name in names {
        let value = match name.as_str() {
            VEC_A_NAME => VectorValue::Dense(random_dense_vec(rng, VEC_A_DIM)),
            VEC_B_NAME => VectorValue::Dense(random_dense_vec(rng, VEC_B_DIM)),
            SPARSE_NAME => VectorValue::Sparse(random_sparse_vector(rng)),
            other => panic!("unexpected vector name: {other}"),
        };
        map.insert(name, value);
    }
    map
}

/// Random 1-2 distinct vector names.
fn random_vector_name_subset(rng: &mut impl Rng) -> Vec<VectorNameBuf> {
    let all = [VEC_A_NAME, VEC_B_NAME, SPARSE_NAME];
    let n = rng.random_range(1..=2);
    all.iter()
        .copied()
        .sample(rng, n)
        .into_iter()
        .map(str::to_string)
        .collect()
}

fn random_vector_name(rng: &mut impl Rng) -> &'static str {
    [VEC_A_NAME, VEC_B_NAME, SPARSE_NAME].choose(rng).unwrap()
}

/// Build a search query appropriate for the chosen vector name.
fn random_query_for_name(rng: &mut impl Rng, name: &str) -> VectorValue {
    match name {
        VEC_A_NAME => VectorValue::Dense(random_dense_vec(rng, VEC_A_DIM)),
        VEC_B_NAME => VectorValue::Dense(random_dense_vec(rng, VEC_B_DIM)),
        SPARSE_NAME => VectorValue::Sparse(random_sparse_vector(rng)),
        other => panic!("unexpected vector name: {other}"),
    }
}

fn random_payload(rng: &mut impl Rng) -> Payload {
    let mut map = Map::new();
    map.insert("num".to_string(), Value::from(rng.random_range(0..100i64)));
    if rng.random_bool(0.5) {
        map.insert("tag".to_string(), Value::from(random_tag(rng)));
    }
    // Always-on fields — payload mutation ops (Set/Overwrite/Delete/Clear) can still drop them.
    map.insert("f".to_string(), Value::from(*FLOATS.choose(rng).unwrap()));
    map.insert("b".to_string(), Value::from(rng.random_bool(0.5)));
    map.insert(
        "d".to_string(),
        Value::from(*DATETIMES.choose(rng).unwrap()),
    );
    let (lat, lon) = random_geo_coords(rng);
    let mut geo = Map::new();
    geo.insert("lat".to_string(), Value::from(lat));
    geo.insert("lon".to_string(), Value::from(lon));
    map.insert("g".to_string(), Value::Object(geo));
    map.insert("t".to_string(), Value::from(*TEXTS.choose(rng).unwrap()));
    Payload(map)
}

fn random_geo_coords(rng: &mut impl Rng) -> (f64, f64) {
    // 0.1-degree snapping: ≈11km separation between adjacent positions, well above any
    // Haversine FP imprecision a radius filter could land on.
    let lat = (rng.random_range(GEO_LAT_LO..GEO_LAT_HI) * 10.0).round() / 10.0;
    let lon = (rng.random_range(GEO_LON_LO..GEO_LON_HI) * 10.0).round() / 10.0;
    (lat, lon)
}

fn random_point(rng: &mut impl Rng) -> (PointIdType, NamedVectors, Payload) {
    (
        random_id(rng),
        random_named_vectors(rng),
        random_payload(rng),
    )
}

fn random_distinct_points(
    rng: &mut impl Rng,
    range: std::ops::RangeInclusive<usize>,
) -> Vec<(PointIdType, NamedVectors, Payload)> {
    let n = rng.random_range(range);
    let mut seen = AHashSet::new();
    let mut points = Vec::with_capacity(n);
    while points.len() < n {
        let (id, vecs, payload) = random_point(rng);
        if seen.insert(id) {
            points.push((id, vecs, payload));
        }
    }
    points
}

fn random_direction(rng: &mut impl Rng) -> Direction {
    if rng.random_bool(0.5) {
        Direction::Asc
    } else {
        Direction::Desc
    }
}

fn random_recommend_strategy(rng: &mut impl Rng) -> RecommendStrategy {
    match rng.random_range(0..3) {
        0 => RecommendStrategy::AverageVector,
        1 => RecommendStrategy::BestScore,
        2 => RecommendStrategy::SumScores,
        _ => unreachable!(),
    }
}

fn random_update_mode(rng: &mut impl Rng) -> UpdateMode {
    match rng.random_range(0..3) {
        0 => UpdateMode::Upsert,
        1 => UpdateMode::InsertOnly,
        2 => UpdateMode::UpdateOnly,
        _ => unreachable!(),
    }
}
