use std::time::{Duration, Instant};

use api::rest::VectorStructOutput;
use common::counter::hardware_accumulator::HwMeasurementAcc;
use common::types::{DetailsLevel, TelemetryDetail};
use segment::types::{WithPayloadInterface, WithVector};
use shard::scroll::ScrollRequestInternal;

use super::Model;
use crate::collection::Collection;
use crate::operations::shard_selector_internal::ShardSelectorInternal;
use crate::operations::types::CountRequestInternal;

pub(super) async fn count_all(collection: &Collection) -> usize {
    collection
        .count(
            CountRequestInternal {
                filter: None,
                exact: true,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("count failed")
        .count
}

pub(super) async fn collect_model_from_collection(collection: &Collection) -> Model {
    let scroll = collection
        .scroll_by(
            ScrollRequestInternal {
                offset: None,
                limit: Some(usize::MAX),
                filter: None,
                with_payload: Some(WithPayloadInterface::Bool(true)),
                with_vector: WithVector::Bool(true),
                order_by: None,
            },
            None,
            &ShardSelectorInternal::All,
            None,
            HwMeasurementAcc::new(),
        )
        .await
        .expect("scroll failed");

    let mut out = Model::new();
    for record in scroll.points {
        let vector = match record.vector.expect("vector missing in scroll result") {
            VectorStructOutput::Single(v) => v,
            other => panic!("unexpected vector variant: {other:?}"),
        };
        let payload = record.payload.unwrap_or_default();
        out.insert(record.id, (vector, payload));
    }
    out
}

pub(super) fn assert_matches_model(actual: &Model, expected: &Model, ctx: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{ctx}: collection has {} points, model has {}",
        actual.len(),
        expected.len(),
    );
    for (id, (expected_vec, expected_payload)) in expected {
        let (actual_vec, actual_payload) = actual
            .get(id)
            .unwrap_or_else(|| panic!("{ctx}: missing id {id:?}"));
        assert_eq!(
            actual_vec, expected_vec,
            "{ctx}: vector mismatch for id {id:?}",
        );
        assert_eq!(
            actual_payload, expected_payload,
            "{ctx}: payload mismatch for id {id:?}",
        );
    }
}

pub(super) async fn wait_for_optimizer(collection: &Collection) {
    let detail = TelemetryDetail {
        level: DetailsLevel::Level3,
        histograms: false,
        per_collection: false,
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let telemetry = collection
            .get_telemetry_data(detail, Duration::from_secs(5))
            .await
            .expect("telemetry failed");
        let optimized: usize = telemetry
            .shards
            .iter()
            .flatten()
            .filter_map(|rs| rs.local.as_ref())
            .map(|local| local.total_optimized_points)
            .sum();
        if optimized > 0 {
            log::debug!("optimizer ran: {optimized} points optimized");
            return;
        }
        assert!(
            Instant::now() < deadline,
            "optimizer did not run within 30s",
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
