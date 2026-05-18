use ahash::AHashSet;
use common::counter::hardware_accumulator::HwMeasurementAcc;
use segment::data_types::vectors::{NamedQuery, VectorStructInternal};
use segment::types::{Payload, PointIdType, SearchParams, WithPayloadInterface, WithVector};
use shard::query::query_enum::QueryEnum;

use super::Model;
use super::op::{Op, match_num_filter};
use crate::collection::Collection;
use crate::operations::CollectionUpdateOperations;
use crate::operations::payload_ops::{DeletePayloadOp, PayloadOps, SetPayloadOp};
use crate::operations::point_ops::{
    PointInsertOperationsInternal, PointOperations, PointStructPersisted, VectorStructPersisted,
    WriteOrdering,
};
use crate::operations::shard_selector_internal::ShardSelectorInternal;
use crate::operations::types::{CoreSearchRequest, CountRequestInternal, PointRequestInternal};

pub(super) async fn apply(collection: &Collection, model: &mut Model, op: &Op) {
    match op {
        Op::Upsert(id, vec, payload) => {
            let point = PointStructPersisted {
                id: *id,
                vector: VectorStructPersisted::Single(vec.clone()),
                payload: Some(payload.clone()),
            };
            let upsert = CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
                PointInsertOperationsInternal::PointsList(vec![point]),
            ));
            collection
                .update_from_client_simple(
                    upsert,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("upsert failed");
            model.insert(*id, (vec.clone(), payload.clone()));
        }
        Op::UpsertBatch(points) => {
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
            collection
                .update_from_client_simple(
                    upsert,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("batch upsert failed");
            for (id, vec, payload) in points {
                model.insert(*id, (vec.clone(), payload.clone()));
            }
        }
        Op::Delete(ids) => {
            let delete =
                CollectionUpdateOperations::PointOperation(PointOperations::DeletePoints {
                    ids: ids.clone(),
                });
            collection
                .update_from_client_simple(
                    delete,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("delete failed");
            for id in ids {
                model.remove(id);
            }
        }
        Op::DeleteByFilter(num) => {
            let filter = match_num_filter(*num);
            let delete = CollectionUpdateOperations::PointOperation(
                PointOperations::DeletePointsByFilter(filter),
            );
            collection
                .update_from_client_simple(
                    delete,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("delete by filter failed");
            model.retain(|_, (_, payload)| {
                payload
                    .0
                    .get("num")
                    .and_then(|v| v.as_i64())
                    .is_none_or(|n| n != *num)
            });
        }
        Op::SetPayload(ids, payload) => {
            let op = CollectionUpdateOperations::PayloadOperation(PayloadOps::SetPayload(
                SetPayloadOp {
                    payload: payload.clone(),
                    points: Some(ids.clone()),
                    filter: None,
                    key: None,
                },
            ));
            collection
                .update_from_client_simple(
                    op,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("set payload failed");
            for id in ids {
                if let Some((_, existing)) = model.get_mut(id) {
                    for (k, v) in &payload.0 {
                        existing.0.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        Op::OverwritePayload(ids, payload) => {
            let op = CollectionUpdateOperations::PayloadOperation(PayloadOps::OverwritePayload(
                SetPayloadOp {
                    payload: payload.clone(),
                    points: Some(ids.clone()),
                    filter: None,
                    key: None,
                },
            ));
            collection
                .update_from_client_simple(
                    op,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("overwrite payload failed");
            for id in ids {
                if let Some((_, existing)) = model.get_mut(id) {
                    *existing = payload.clone();
                }
            }
        }
        Op::DeletePayload(ids, keys) => {
            let op = CollectionUpdateOperations::PayloadOperation(PayloadOps::DeletePayload(
                DeletePayloadOp {
                    keys: keys.clone(),
                    points: Some(ids.clone()),
                    filter: None,
                },
            ));
            collection
                .update_from_client_simple(
                    op,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("delete payload failed");
            for id in ids {
                if let Some((_, existing)) = model.get_mut(id) {
                    for k in keys {
                        existing.0.remove(&k.to_string());
                    }
                }
            }
        }
        Op::ClearPayload(ids) => {
            let op = CollectionUpdateOperations::PayloadOperation(PayloadOps::ClearPayload {
                points: ids.clone(),
            });
            collection
                .update_from_client_simple(
                    op,
                    true,
                    None,
                    WriteOrdering::default(),
                    HwMeasurementAcc::new(),
                )
                .await
                .expect("clear payload failed");
            for id in ids {
                if let Some((_, existing)) = model.get_mut(id) {
                    *existing = Payload::default();
                }
            }
        }
        Op::CreateIndex(field, schema) => {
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
        Op::DropIndex(field) => {
            collection
                .drop_payload_index(field.clone())
                .await
                .expect("drop index failed");
        }
        Op::Retrieve(ids) => {
            let records = collection
                .retrieve(
                    PointRequestInternal {
                        ids: ids.clone(),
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
                assert_eq!(
                    model.contains_key(id),
                    returned.contains(id),
                    "retrieve membership mismatch for id {id:?}",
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
        Op::Search {
            query,
            limit,
            exact,
        } => {
            let results = collection
                .search(
                    CoreSearchRequest {
                        query: QueryEnum::Nearest(NamedQuery::default_dense(query.clone())),
                        filter: None,
                        params: Some(SearchParams {
                            exact: *exact,
                            ..Default::default()
                        }),
                        limit: *limit,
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
            let expected_len = (*limit).min(model.len());
            assert_eq!(
                results.len(),
                expected_len,
                "search(exact={exact}) returned {} points, expected {}",
                results.len(),
                expected_len,
            );
            for record in &results {
                assert!(
                    model.contains_key(&record.id),
                    "search(exact={exact}) returned unknown id {:?}",
                    record.id,
                );
            }
        }
        Op::CountByFilter(num) => {
            let actual = collection
                .count(
                    CountRequestInternal {
                        filter: Some(match_num_filter(*num)),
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
                .filter(|(_, p)| p.0.get("num").and_then(|v| v.as_i64()) == Some(*num))
                .count();
            assert_eq!(actual, expected, "count(num=={num}) mismatch");
        }
    }
}
