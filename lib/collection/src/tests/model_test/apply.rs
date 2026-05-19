use std::collections::HashMap;

use ahash::AHashSet;
use api::rest::RecommendStrategy;
use common::counter::hardware_accumulator::HwMeasurementAcc;
use segment::data_types::order_by::{Direction, OrderBy, OrderByInterface, OrderValue};
use segment::data_types::vectors::{NamedQuery, VectorInternal, VectorStructInternal};
use segment::json_path::JsonPath;
use segment::types::{
    Payload, PayloadFieldSchema, PointIdType, SearchParams, VectorNameBuf, WithPayloadInterface,
    WithVector,
};
use shard::query::query_enum::QueryEnum;
use shard::scroll::ScrollRequestInternal;

use super::op::{
    NamedVectors, Op, canonical_sparse, has_num, match_num_filter, match_tag_filter,
    model_entry_from, num_matches, tag_matches,
};
use super::{Model, VectorValue};
use crate::collection::Collection;
use crate::operations::CollectionUpdateOperations;
use crate::operations::payload_ops::{DeletePayloadOp, PayloadOps, SetPayloadOp};
use crate::operations::point_ops::{
    ConditionalInsertOperationInternal, PointIdsList, PointInsertOperationsInternal,
    PointOperations, PointStructPersisted, UpdateMode, VectorPersisted, VectorStructPersisted,
    WriteOrdering,
};
use crate::operations::shard_selector_internal::ShardSelectorInternal;
use crate::operations::types::{
    CoreSearchRequest, CountRequestInternal, PointRequestInternal, RecommendExample,
    RecommendRequestInternal, UsingVector,
};
use crate::operations::vector_ops::{PointVectorsPersisted, UpdateVectorsOp, VectorOperations};
use crate::recommendations::recommend_by;

pub(super) async fn apply(collection: &Collection, model: &mut Model, op: &Op) {
    match op {
        Op::Upsert(id, vecs, payload) => apply_upsert(collection, model, *id, vecs, payload).await,
        Op::UpsertBatch(points) => apply_upsert_batch(collection, model, points).await,
        Op::Delete(ids) => apply_delete(collection, model, ids).await,
        Op::DeleteByFilter(num) => apply_delete_by_filter(collection, model, *num).await,
        Op::SetPayload(ids, payload) => apply_set_payload(collection, model, ids, payload).await,
        Op::OverwritePayload(ids, payload) => {
            apply_overwrite_payload(collection, model, ids, payload).await
        }
        Op::DeletePayload(ids, keys) => apply_delete_payload(collection, model, ids, keys).await,
        Op::ClearPayload(ids) => apply_clear_payload(collection, model, ids).await,
        Op::CreateIndex(field, schema) => apply_create_index(collection, field, schema).await,
        Op::DropIndex(field) => apply_drop_index(collection, field).await,
        Op::Retrieve(ids) => apply_retrieve(collection, model, ids).await,
        Op::Search {
            vector_name,
            query,
            limit,
            exact,
            filter_num,
        } => {
            apply_search(
                collection,
                model,
                vector_name,
                query,
                *limit,
                *exact,
                *filter_num,
            )
            .await
        }
        Op::CountByNum(num) => apply_count_by_num(collection, model, *num).await,
        Op::UpsertConditional {
            points,
            condition_num,
            mode,
        } => apply_upsert_conditional(collection, model, points, *condition_num, *mode).await,
        Op::UpdateVectors {
            points,
            condition_num,
        } => apply_update_vectors(collection, model, points, *condition_num).await,
        Op::DeleteVectors { ids, names } => {
            apply_delete_vectors(collection, model, ids, names).await
        }
        Op::DeleteVectorsByFilter { num, names } => {
            apply_delete_vectors_by_filter(collection, model, *num, names).await
        }
        Op::ScrollFilteredByNum(num) => apply_scroll_filtered_by_num(collection, model, *num).await,
        Op::CountByTag(tag) => apply_count_by_tag(collection, model, tag).await,
        Op::ScrollFilteredByTag(tag) => apply_scroll_filtered_by_tag(collection, model, tag).await,
        Op::ScrollOrdered(direction) => apply_scroll_ordered(collection, model, *direction).await,
        Op::Recommend {
            positive,
            negative,
            limit,
            strategy,
            vector_name,
        } => {
            apply_recommend(
                collection,
                model,
                positive,
                negative,
                *limit,
                *strategy,
                vector_name,
            )
            .await
        }
    }
}

// ───── shared utilities ─────────────────────────────────────────────────────

/// Submit a write op through the standard path and panic with the engine error on failure.
async fn apply_update(collection: &Collection, op: CollectionUpdateOperations, ctx: &str) {
    collection
        .update_from_client_simple(
            op,
            true,
            None,
            WriteOrdering::default(),
            HwMeasurementAcc::new(),
        )
        .await
        .unwrap_or_else(|e| panic!("{ctx} failed: {e:?}"));
}

/// Assert two id sets are equal; on failure, panic with only the symmetric difference
/// instead of dumping both full sets (much friendlier when sets have hundreds of entries).
fn assert_id_sets_eq(
    returned: &AHashSet<PointIdType>,
    expected: &AHashSet<PointIdType>,
    ctx: &str,
) {
    if returned == expected {
        return;
    }
    let missing: Vec<_> = expected.difference(returned).copied().collect();
    let extra: Vec<_> = returned.difference(expected).copied().collect();
    panic!(
        "{ctx}: id-set mismatch (returned {} ids, expected {}); \
         missing from returned: {missing:?}; \
         extra in returned: {extra:?}",
        returned.len(),
        expected.len(),
    );
}

/// Convert the test-side `NamedVectors` into the on-the-wire `VectorStructPersisted::Named`.
fn to_named_persisted(vecs: &NamedVectors) -> VectorStructPersisted {
    let mut map: HashMap<VectorNameBuf, VectorPersisted> = HashMap::new();
    for (name, value) in vecs {
        let persisted = match value {
            VectorValue::Dense(v) => VectorPersisted::Dense(v.clone()),
            VectorValue::Sparse(s) => VectorPersisted::Sparse(s.clone()),
        };
        map.insert(name.clone(), persisted);
    }
    VectorStructPersisted::Named(map)
}

// ───── per-variant handlers ────────────────────────────────────────────────

async fn apply_upsert(
    collection: &Collection,
    model: &mut Model,
    id: PointIdType,
    vecs: &NamedVectors,
    payload: &Payload,
) {
    let point = PointStructPersisted {
        id,
        vector: to_named_persisted(vecs),
        payload: Some(payload.clone()),
    };
    let upsert = CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
        PointInsertOperationsInternal::PointsList(vec![point]),
    ));
    apply_update(collection, upsert, "upsert").await;
    model.insert(id, model_entry_from(vecs, payload));
}

async fn apply_upsert_batch(
    collection: &Collection,
    model: &mut Model,
    points: &[(PointIdType, NamedVectors, Payload)],
) {
    let persisted: Vec<_> = points
        .iter()
        .map(|(id, vecs, payload)| PointStructPersisted {
            id: *id,
            vector: to_named_persisted(vecs),
            payload: Some(payload.clone()),
        })
        .collect();
    let upsert = CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
        PointInsertOperationsInternal::PointsList(persisted),
    ));
    apply_update(collection, upsert, "batch upsert").await;
    for (id, vecs, payload) in points {
        model.insert(*id, model_entry_from(vecs, payload));
    }
}

async fn apply_delete(collection: &Collection, model: &mut Model, ids: &[PointIdType]) {
    let delete = CollectionUpdateOperations::PointOperation(PointOperations::DeletePoints {
        ids: ids.to_vec(),
    });
    apply_update(collection, delete, "delete").await;
    for id in ids {
        model.remove(id);
    }
}

async fn apply_delete_by_filter(collection: &Collection, model: &mut Model, num: i64) {
    let delete = CollectionUpdateOperations::PointOperation(PointOperations::DeletePointsByFilter(
        match_num_filter(num),
    ));
    apply_update(collection, delete, "delete by filter").await;
    model.retain(|_, entry| !num_matches(&entry.payload, num));
}

async fn apply_set_payload(
    collection: &Collection,
    model: &mut Model,
    ids: &[PointIdType],
    payload: &Payload,
) {
    let op = CollectionUpdateOperations::PayloadOperation(PayloadOps::SetPayload(SetPayloadOp {
        payload: payload.clone(),
        points: Some(ids.to_vec()),
        filter: None,
        key: None,
    }));
    apply_update(collection, op, "set payload").await;
    for id in ids {
        if let Some(entry) = model.get_mut(id) {
            for (k, v) in &payload.0 {
                entry.payload.0.insert(k.clone(), v.clone());
            }
        }
    }
}

async fn apply_overwrite_payload(
    collection: &Collection,
    model: &mut Model,
    ids: &[PointIdType],
    payload: &Payload,
) {
    let op =
        CollectionUpdateOperations::PayloadOperation(PayloadOps::OverwritePayload(SetPayloadOp {
            payload: payload.clone(),
            points: Some(ids.to_vec()),
            filter: None,
            key: None,
        }));
    apply_update(collection, op, "overwrite payload").await;
    for id in ids {
        if let Some(entry) = model.get_mut(id) {
            entry.payload = payload.clone();
        }
    }
}

async fn apply_delete_payload(
    collection: &Collection,
    model: &mut Model,
    ids: &[PointIdType],
    keys: &[JsonPath],
) {
    let op =
        CollectionUpdateOperations::PayloadOperation(PayloadOps::DeletePayload(DeletePayloadOp {
            keys: keys.to_vec(),
            points: Some(ids.to_vec()),
            filter: None,
        }));
    apply_update(collection, op, "delete payload").await;
    for id in ids {
        if let Some(entry) = model.get_mut(id) {
            for k in keys {
                entry.payload.0.remove(&k.to_string());
            }
        }
    }
}

async fn apply_clear_payload(collection: &Collection, model: &mut Model, ids: &[PointIdType]) {
    let op = CollectionUpdateOperations::PayloadOperation(PayloadOps::ClearPayload {
        points: ids.to_vec(),
    });
    apply_update(collection, op, "clear payload").await;
    for id in ids {
        if let Some(entry) = model.get_mut(id) {
            entry.payload = Payload::default();
        }
    }
}

async fn apply_create_index(
    collection: &Collection,
    field: &JsonPath,
    schema: &PayloadFieldSchema,
) {
    collection
        .create_payload_index_with_wait(
            field.clone(),
            schema.clone(),
            true,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("create index failed");
}

async fn apply_drop_index(collection: &Collection, field: &JsonPath) {
    collection
        .drop_payload_index(field.clone())
        .await
        .expect("drop index failed");
}

async fn apply_retrieve(collection: &Collection, model: &Model, ids: &[PointIdType]) {
    let records = collection
        .retrieve(
            PointRequestInternal {
                ids: ids.to_vec(),
                with_payload: Some(WithPayloadInterface::Bool(true)),
                with_vector: WithVector::Bool(true),
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("retrieve failed");
    let returned: AHashSet<PointIdType> = records.iter().map(|r| r.id).collect();
    for id in ids {
        let in_model = model.contains_key(id);
        let in_returned = returned.contains(id);
        assert!(
            in_model == in_returned,
            "retrieve membership mismatch for id {id:?}: model={in_model}, returned={in_returned}",
        );
    }
    for record in &records {
        let entry = model
            .get(&record.id)
            .unwrap_or_else(|| panic!("retrieve returned unknown id {:?}", record.id));
        let named = match record.vector.as_ref().expect("retrieve vector missing") {
            VectorStructInternal::Named(m) => m,
            other => panic!("expected Named vector struct, got {other:?}"),
        };
        assert_named_vectors_match(named, &entry.vectors, record.id);
        let actual_payload = record.payload.clone().unwrap_or_default();
        assert_eq!(
            &actual_payload, &entry.payload,
            "retrieve payload mismatch for id {:?}",
            record.id,
        );
    }
}

/// Compare a returned `HashMap<VectorName, VectorInternal>` against the model's `NamedVectors`.
fn assert_named_vectors_match(
    returned: &HashMap<VectorNameBuf, VectorInternal>,
    expected: &NamedVectors,
    id: PointIdType,
) {
    // Returned names should be a subset of expected (vectors may have been deleted from a point;
    // the engine returns whatever is currently present).
    for (name, ret_vec) in returned {
        let exp = expected.get(name).unwrap_or_else(|| {
            panic!("retrieve for {id:?} returned vector `{name}` that the model doesn't have")
        });
        match (ret_vec, exp) {
            (VectorInternal::Dense(a), VectorValue::Dense(b)) => {
                assert_eq!(a, b, "dense vector `{name}` mismatch for id {id:?}");
            }
            (VectorInternal::Sparse(a), VectorValue::Sparse(b)) => {
                assert_eq!(
                    &canonical_sparse(a),
                    b,
                    "sparse vector `{name}` mismatch for id {id:?}",
                );
            }
            (other_a, other_b) => panic!(
                "vector type mismatch for `{name}` id {id:?}: engine returned {other_a:?}, \
                 model has {other_b:?}",
            ),
        }
    }
    // Each model-side vector should also appear in the returned map.
    for (name, _) in expected {
        assert!(
            returned.contains_key(name),
            "retrieve for {id:?} is missing vector `{name}` that the model has",
        );
    }
}

async fn apply_search(
    collection: &Collection,
    model: &Model,
    vector_name: &str,
    query: &VectorValue,
    limit: usize,
    exact: bool,
    filter_num: Option<i64>,
) {
    let internal_query = match query {
        VectorValue::Dense(v) => VectorInternal::Dense(v.clone()),
        VectorValue::Sparse(s) => VectorInternal::Sparse(s.clone()),
    };
    let named_query = NamedQuery::new(internal_query, vector_name);
    let results = collection
        .search(
            CoreSearchRequest {
                query: QueryEnum::Nearest(named_query),
                filter: filter_num.map(match_num_filter),
                params: Some(SearchParams {
                    exact,
                    ..Default::default()
                }),
                limit,
                offset: 0,
                with_payload: None,
                with_vector: None,
                score_threshold: None,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("search failed");
    // Candidates = points that (a) have the queried vector populated and (b) pass the optional
    // filter. Points missing the vector aren't searchable.
    let candidate_count = model
        .values()
        .filter(|entry| entry.vectors.contains_key(vector_name))
        .filter(|entry| filter_num.is_none_or(|n| num_matches(&entry.payload, n)))
        .count();
    let expected_len = limit.min(candidate_count);
    // For dense exact=true we have an exact scan so the result is exactly the top-k.
    // For dense exact=false (HNSW), the engine may legally return fewer than expected when the
    // filter is restrictive or recall is below 1.0.
    // For sparse search, the effective candidate set is "points with non-zero overlap with the
    // query" rather than "all points with the vector populated", which is data-dependent and
    // smaller than `candidate_count`. So sparse search is always an upper bound.
    let strict = exact && matches!(query, VectorValue::Dense(_));
    if strict {
        assert_eq!(
            results.len(),
            expected_len,
            "search(exact, name={vector_name}, filter={filter_num:?}) returned {} points, expected {}",
            results.len(),
            expected_len,
        );
    } else {
        assert!(
            results.len() <= expected_len,
            "search(approx, name={vector_name}, filter={filter_num:?}) returned {} points, expected at most {}",
            results.len(),
            expected_len,
        );
    }
    for record in &results {
        let entry = model
            .get(&record.id)
            .unwrap_or_else(|| panic!("search returned unknown id {:?}", record.id));
        assert!(
            entry.vectors.contains_key(vector_name),
            "search returned id {:?} that doesn't have vector `{vector_name}`",
            record.id,
        );
        if let Some(n) = filter_num {
            assert!(
                num_matches(&entry.payload, n),
                "search(filter num=={n}) returned id {:?} that does not match",
                record.id,
            );
        }
    }
}

async fn apply_count_by_num(collection: &Collection, model: &Model, num: i64) {
    let actual = collection
        .count(
            CountRequestInternal {
                filter: Some(match_num_filter(num)),
                exact: true,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("count by filter failed")
        .count;
    let expected = model
        .values()
        .filter(|entry| num_matches(&entry.payload, num))
        .count();
    assert_eq!(actual, expected, "count(num=={num}) mismatch");
}

async fn apply_upsert_conditional(
    collection: &Collection,
    model: &mut Model,
    points: &[(PointIdType, NamedVectors, Payload)],
    condition_num: i64,
    mode: UpdateMode,
) {
    let persisted: Vec<_> = points
        .iter()
        .map(|(id, vecs, payload)| PointStructPersisted {
            id: *id,
            vector: to_named_persisted(vecs),
            payload: Some(payload.clone()),
        })
        .collect();
    let conditional = CollectionUpdateOperations::PointOperation(
        PointOperations::UpsertPointsConditional(ConditionalInsertOperationInternal {
            points_op: PointInsertOperationsInternal::PointsList(persisted),
            condition: match_num_filter(condition_num),
            update_mode: Some(mode),
        }),
    );
    apply_update(collection, conditional, "conditional upsert").await;
    for (id, vecs, payload) in points {
        let existing = model.get(id);
        let should_apply = match (mode, existing) {
            (UpdateMode::Upsert, None) => true,
            (UpdateMode::Upsert, Some(entry)) => num_matches(&entry.payload, condition_num),
            (UpdateMode::InsertOnly, None) => true,
            (UpdateMode::InsertOnly, Some(_)) => false,
            (UpdateMode::UpdateOnly, None) => false,
            (UpdateMode::UpdateOnly, Some(entry)) => num_matches(&entry.payload, condition_num),
        };
        if should_apply {
            model.insert(*id, model_entry_from(vecs, payload));
        }
    }
}

async fn apply_update_vectors(
    collection: &Collection,
    model: &mut Model,
    points: &[(PointIdType, NamedVectors)],
    condition_num: Option<i64>,
) {
    let persisted: Vec<_> = points
        .iter()
        .map(|(id, vecs)| PointVectorsPersisted {
            id: *id,
            vector: to_named_persisted(vecs),
        })
        .collect();
    let op = CollectionUpdateOperations::VectorOperation(VectorOperations::UpdateVectors(
        UpdateVectorsOp {
            points: persisted,
            update_filter: condition_num.map(match_num_filter),
        },
    ));
    apply_update(collection, op, "update vectors").await;
    for (id, partial) in points {
        if let Some(entry) = model.get_mut(id) {
            let passes = condition_num.is_none_or(|n| num_matches(&entry.payload, n));
            if passes {
                for (name, value) in partial {
                    entry.vectors.insert(name.clone(), value.clone());
                }
            }
        }
    }
}

async fn apply_delete_vectors(
    collection: &Collection,
    model: &mut Model,
    ids: &[PointIdType],
    names: &[VectorNameBuf],
) {
    let op = CollectionUpdateOperations::VectorOperation(VectorOperations::DeleteVectors(
        PointIdsList {
            points: ids.to_vec(),
            shard_key: None,
        },
        names.to_vec(),
    ));
    apply_update(collection, op, "delete vectors").await;
    for id in ids {
        if let Some(entry) = model.get_mut(id) {
            for name in names {
                entry.vectors.remove(name);
            }
        }
    }
}

async fn apply_delete_vectors_by_filter(
    collection: &Collection,
    model: &mut Model,
    num: i64,
    names: &[VectorNameBuf],
) {
    let op = CollectionUpdateOperations::VectorOperation(VectorOperations::DeleteVectorsByFilter(
        match_num_filter(num),
        names.to_vec(),
    ));
    apply_update(collection, op, "delete vectors by filter").await;
    for entry in model.values_mut() {
        if num_matches(&entry.payload, num) {
            for name in names {
                entry.vectors.remove(name);
            }
        }
    }
}

async fn apply_scroll_filtered_by_num(collection: &Collection, model: &Model, num: i64) {
    let scroll = collection
        .scroll_by(
            ScrollRequestInternal {
                offset: None,
                limit: Some(usize::MAX),
                filter: Some(match_num_filter(num)),
                with_payload: Some(WithPayloadInterface::Bool(false)),
                with_vector: WithVector::Bool(false),
                order_by: None,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("scroll(filtered) failed");
    let returned: AHashSet<PointIdType> = scroll.points.iter().map(|r| r.id).collect();
    let expected: AHashSet<PointIdType> = model
        .iter()
        .filter(|(_, entry)| num_matches(&entry.payload, num))
        .map(|(id, _)| *id)
        .collect();
    assert_id_sets_eq(&returned, &expected, &format!("scroll(num=={num})"));
}

async fn apply_count_by_tag(collection: &Collection, model: &Model, tag: &str) {
    let actual = collection
        .count(
            CountRequestInternal {
                filter: Some(match_tag_filter(tag)),
                exact: true,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("count by tag failed")
        .count;
    let expected = model
        .values()
        .filter(|entry| tag_matches(&entry.payload, tag))
        .count();
    assert_eq!(actual, expected, "count(tag=={tag:?}) mismatch");
}

async fn apply_scroll_filtered_by_tag(collection: &Collection, model: &Model, tag: &str) {
    let scroll = collection
        .scroll_by(
            ScrollRequestInternal {
                offset: None,
                limit: Some(usize::MAX),
                filter: Some(match_tag_filter(tag)),
                with_payload: Some(WithPayloadInterface::Bool(false)),
                with_vector: WithVector::Bool(false),
                order_by: None,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("scroll(filtered by tag) failed");
    let returned: AHashSet<PointIdType> = scroll.points.iter().map(|r| r.id).collect();
    let expected: AHashSet<PointIdType> = model
        .iter()
        .filter(|(_, entry)| tag_matches(&entry.payload, tag))
        .map(|(id, _)| *id)
        .collect();
    assert_id_sets_eq(&returned, &expected, &format!("scroll(tag=={tag:?})"));
}

async fn apply_scroll_ordered(collection: &Collection, model: &Model, direction: Direction) {
    let scroll = collection
        .scroll_by(
            ScrollRequestInternal {
                offset: None,
                limit: Some(usize::MAX),
                filter: None,
                with_payload: Some(WithPayloadInterface::Bool(false)),
                with_vector: WithVector::Bool(false),
                order_by: Some(OrderByInterface::Struct(OrderBy {
                    key: "num".parse().unwrap(),
                    direction: Some(direction),
                    start_from: None,
                })),
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("scroll(ordered) failed");

    // Pull (id, num) pairs from order_value on each record.
    let returned: Vec<(PointIdType, i64)> = scroll
        .points
        .iter()
        .map(|r| {
            let n = match r.order_value.as_ref().expect("order_value missing") {
                OrderValue::Int(i) => *i,
                other @ OrderValue::Float(_) => {
                    panic!("unexpected order_value variant: {other:?}")
                }
            };
            (r.id, n)
        })
        .collect();

    // 1. order_value must match the model's `num` for each returned id.
    for (id, n) in &returned {
        let entry = model.get(id).expect("ordered scroll returned unknown id");
        let model_num = entry
            .payload
            .0
            .get("num")
            .and_then(|v| v.as_i64())
            .expect("ordered scroll returned id without `num`");
        assert_eq!(
            *n, model_num,
            "ordered scroll order_value disagrees with model for id {id:?}",
        );
    }

    // 2. Returned order_values must be monotonic.
    for w in returned.windows(2) {
        let ok = match direction {
            Direction::Asc => w[0].1 <= w[1].1,
            Direction::Desc => w[0].1 >= w[1].1,
        };
        assert!(
            ok,
            "ordered scroll not monotonic ({direction:?}): {} then {}",
            w[0].1, w[1].1,
        );
    }

    // 3. Every model point with a `num` must appear in the result.
    let returned_ids: AHashSet<PointIdType> = returned.iter().map(|(id, _)| *id).collect();
    let expected_ids: AHashSet<PointIdType> = model
        .iter()
        .filter(|(_, entry)| has_num(&entry.payload))
        .map(|(id, _)| *id)
        .collect();
    assert_id_sets_eq(&returned_ids, &expected_ids, "ordered scroll");
}

async fn apply_recommend(
    collection: &Collection,
    model: &Model,
    positive: &[PointIdType],
    negative: &[PointIdType],
    limit: usize,
    strategy: RecommendStrategy,
    vector_name: &str,
) {
    let results = recommend_by(
        RecommendRequestInternal {
            positive: positive
                .iter()
                .map(|id| RecommendExample::PointId(*id))
                .collect(),
            negative: negative
                .iter()
                .map(|id| RecommendExample::PointId(*id))
                .collect(),
            limit,
            strategy: Some(strategy),
            using: Some(UsingVector::Name(vector_name.to_string())),
            ..Default::default()
        },
        collection,
        |_name| async { unreachable!("no cross-collection lookup in this test") },
        None,
        ShardSelectorInternal::All,
        None,
        HwMeasurementAcc::new(),
    )
    .await
    .expect("recommend failed");

    let excluded: AHashSet<PointIdType> = positive.iter().chain(negative.iter()).copied().collect();
    // Candidate points must (a) not be excluded and (b) have the requested vector populated.
    let candidate_count = model
        .iter()
        .filter(|(id, _)| !excluded.contains(id))
        .filter(|(_, entry)| entry.vectors.contains_key(vector_name))
        .count();
    let expected_len = limit.min(candidate_count);
    // `recommend_by` defaults to `params: None` which lowers to an approximate search; we only
    // assert an upper bound.
    assert!(
        results.len() <= expected_len,
        "recommend(name={vector_name}, {strategy:?}) returned {} points, expected at most {}",
        results.len(),
        expected_len,
    );
    for record in &results {
        let entry = model.get(&record.id).unwrap_or_else(|| {
            panic!(
                "recommend({strategy:?}) returned unknown id {:?}",
                record.id
            )
        });
        assert!(
            entry.vectors.contains_key(vector_name),
            "recommend returned id {:?} that doesn't have vector `{vector_name}`",
            record.id,
        );
        assert!(
            !excluded.contains(&record.id),
            "recommend({strategy:?}) returned excluded id {:?}",
            record.id,
        );
    }
}
