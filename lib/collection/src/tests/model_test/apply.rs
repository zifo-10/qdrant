use ahash::AHashSet;
use api::rest::RecommendStrategy;
use common::counter::hardware_accumulator::HwMeasurementAcc;
use segment::data_types::order_by::{Direction, OrderBy, OrderByInterface, OrderValue};
use segment::data_types::vectors::{NamedQuery, VectorStructInternal};
use segment::json_path::JsonPath;
use segment::types::{
    Payload, PayloadFieldSchema, PointIdType, SearchParams, WithPayloadInterface, WithVector,
};
use shard::query::query_enum::QueryEnum;
use shard::scroll::ScrollRequestInternal;

use super::Model;
use super::op::{Op, has_num, match_num_filter, match_tag_filter, num_matches, tag_matches};
use crate::collection::Collection;
use crate::operations::CollectionUpdateOperations;
use crate::operations::payload_ops::{DeletePayloadOp, PayloadOps, SetPayloadOp};
use crate::operations::point_ops::{
    ConditionalInsertOperationInternal, PointInsertOperationsInternal, PointOperations,
    PointStructPersisted, UpdateMode, VectorStructPersisted, WriteOrdering,
};
use crate::operations::shard_selector_internal::ShardSelectorInternal;
use crate::operations::types::{
    CoreSearchRequest, CountRequestInternal, PointRequestInternal, RecommendExample,
    RecommendRequestInternal,
};
use crate::operations::vector_ops::{PointVectorsPersisted, UpdateVectorsOp, VectorOperations};
use crate::recommendations::recommend_by;

pub(super) async fn apply(collection: &Collection, model: &mut Model, op: &Op) {
    match op {
        Op::Upsert(id, vec, payload) => apply_upsert(collection, model, *id, vec, payload).await,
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
            query,
            limit,
            exact,
            filter_num,
        } => apply_search(collection, model, query, *limit, *exact, *filter_num).await,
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
        Op::ScrollFilteredByNum(num) => apply_scroll_filtered_by_num(collection, model, *num).await,
        Op::CountByTag(tag) => apply_count_by_tag(collection, model, tag).await,
        Op::ScrollFilteredByTag(tag) => apply_scroll_filtered_by_tag(collection, model, tag).await,
        Op::ScrollOrdered(direction) => apply_scroll_ordered(collection, model, *direction).await,
        Op::Recommend {
            positive,
            negative,
            limit,
            strategy,
        } => apply_recommend(collection, model, positive, negative, *limit, *strategy).await,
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

// ───── per-variant handlers ────────────────────────────────────────────────

async fn apply_upsert(
    collection: &Collection,
    model: &mut Model,
    id: PointIdType,
    vec: &[f32],
    payload: &Payload,
) {
    let point = PointStructPersisted {
        id,
        vector: VectorStructPersisted::Single(vec.to_vec()),
        payload: Some(payload.clone()),
    };
    let upsert = CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
        PointInsertOperationsInternal::PointsList(vec![point]),
    ));
    apply_update(collection, upsert, "upsert").await;
    model.insert(id, (vec.to_vec(), payload.clone()));
}

async fn apply_upsert_batch(
    collection: &Collection,
    model: &mut Model,
    points: &[(PointIdType, Vec<f32>, Payload)],
) {
    let persisted: Vec<_> = points
        .iter()
        .map(|(id, vec, payload)| PointStructPersisted {
            id: *id,
            vector: VectorStructPersisted::Single(vec.clone()),
            payload: Some(payload.clone()),
        })
        .collect();
    let upsert = CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
        PointInsertOperationsInternal::PointsList(persisted),
    ));
    apply_update(collection, upsert, "batch upsert").await;
    for (id, vec, payload) in points {
        model.insert(*id, (vec.clone(), payload.clone()));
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
    model.retain(|_, (_, payload)| !num_matches(payload, num));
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
        if let Some((_, existing)) = model.get_mut(id) {
            for (k, v) in &payload.0 {
                existing.0.insert(k.clone(), v.clone());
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
        if let Some((_, existing)) = model.get_mut(id) {
            *existing = payload.clone();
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
        if let Some((_, existing)) = model.get_mut(id) {
            for k in keys {
                existing.0.remove(&k.to_string());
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
        if let Some((_, existing)) = model.get_mut(id) {
            *existing = Payload::default();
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
        let (model_vec, model_payload) = model
            .get(&record.id)
            .unwrap_or_else(|| panic!("retrieve returned unknown id {:?}", record.id));
        let actual_vec = match record.vector.as_ref().expect("retrieve vector missing") {
            VectorStructInternal::Single(v) => v,
            other => panic!("unexpected retrieve vector variant: {other:?}"),
        };
        assert_eq!(
            actual_vec, model_vec,
            "retrieve vector mismatch for id {:?}",
            record.id,
        );
        let actual_payload = record.payload.clone().unwrap_or_default();
        assert_eq!(
            &actual_payload, model_payload,
            "retrieve payload mismatch for id {:?}",
            record.id,
        );
    }
}

async fn apply_search(
    collection: &Collection,
    model: &Model,
    query: &[f32],
    limit: usize,
    exact: bool,
    filter_num: Option<i64>,
) {
    let results = collection
        .search(
            CoreSearchRequest {
                query: QueryEnum::Nearest(NamedQuery::default_dense(query.to_vec())),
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
    let candidate_count = match filter_num {
        None => model.len(),
        Some(n) => model.values().filter(|(_, p)| num_matches(p, n)).count(),
    };
    let expected_len = limit.min(candidate_count);
    // For exact=true we have an exact scan so the result is exactly the top-k.
    // For exact=false (HNSW), the graph may legally return fewer than expected when the filter
    // is restrictive or recall is below 1.0, so we only assert an upper bound.
    if exact {
        assert_eq!(
            results.len(),
            expected_len,
            "search(exact, filter={filter_num:?}) returned {} points, expected {}",
            results.len(),
            expected_len,
        );
    } else {
        assert!(
            results.len() <= expected_len,
            "search(hnsw, filter={filter_num:?}) returned {} points, expected at most {}",
            results.len(),
            expected_len,
        );
    }
    for record in &results {
        assert!(
            model.contains_key(&record.id),
            "search returned unknown id {:?}",
            record.id,
        );
        if let Some(n) = filter_num {
            let payload = &model[&record.id].1;
            assert!(
                num_matches(payload, n),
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
    let expected = model.values().filter(|(_, p)| num_matches(p, num)).count();
    assert_eq!(actual, expected, "count(num=={num}) mismatch");
}

async fn apply_upsert_conditional(
    collection: &Collection,
    model: &mut Model,
    points: &[(PointIdType, Vec<f32>, Payload)],
    condition_num: i64,
    mode: UpdateMode,
) {
    let persisted: Vec<_> = points
        .iter()
        .map(|(id, vec, payload)| PointStructPersisted {
            id: *id,
            vector: VectorStructPersisted::Single(vec.clone()),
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
    for (id, vec, payload) in points {
        let existing = model.get(id);
        let should_apply = match (mode, existing) {
            (UpdateMode::Upsert, None) => true,
            (UpdateMode::Upsert, Some((_, p))) => num_matches(p, condition_num),
            (UpdateMode::InsertOnly, None) => true,
            (UpdateMode::InsertOnly, Some(_)) => false,
            (UpdateMode::UpdateOnly, None) => false,
            (UpdateMode::UpdateOnly, Some((_, p))) => num_matches(p, condition_num),
        };
        if should_apply {
            model.insert(*id, (vec.clone(), payload.clone()));
        }
    }
}

async fn apply_update_vectors(
    collection: &Collection,
    model: &mut Model,
    points: &[(PointIdType, Vec<f32>)],
    condition_num: Option<i64>,
) {
    let persisted: Vec<_> = points
        .iter()
        .map(|(id, vec)| PointVectorsPersisted {
            id: *id,
            vector: VectorStructPersisted::Single(vec.clone()),
        })
        .collect();
    let op = CollectionUpdateOperations::VectorOperation(VectorOperations::UpdateVectors(
        UpdateVectorsOp {
            points: persisted,
            update_filter: condition_num.map(match_num_filter),
        },
    ));
    apply_update(collection, op, "update vectors").await;
    for (id, vec) in points {
        if let Some((existing_vec, payload)) = model.get_mut(id) {
            let passes = condition_num.is_none_or(|n| num_matches(payload, n));
            if passes {
                *existing_vec = vec.clone();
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
        .filter(|(_, (_, p))| num_matches(p, num))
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
    let expected = model.values().filter(|(_, p)| tag_matches(p, tag)).count();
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
        .filter(|(_, (_, p))| tag_matches(p, tag))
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
        let payload = &model.get(id).expect("ordered scroll returned unknown id").1;
        let model_num = payload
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
        .filter(|(_, (_, p))| has_num(p))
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
    let candidate_count = model.len().saturating_sub(excluded.len());
    let expected_len = limit.min(candidate_count);
    // `recommend_by` defaults to `params: None` which lowers to an HNSW search; the graph
    // may legally return fewer than expected, so we only assert an upper bound.
    assert!(
        results.len() <= expected_len,
        "recommend({strategy:?}) returned {} points, expected at most {}",
        results.len(),
        expected_len,
    );
    for record in &results {
        assert!(
            model.contains_key(&record.id),
            "recommend({strategy:?}) returned unknown id {:?}",
            record.id,
        );
        assert!(
            !excluded.contains(&record.id),
            "recommend({strategy:?}) returned excluded id {:?}",
            record.id,
        );
    }
}
