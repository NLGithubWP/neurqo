import numpy as np
import pytest
import torch

from model.encoders.predicate_distribution import BIN_COUNT, SUMMARY_DIM
from model.encoders.query_graph import CatalogInfo
from model.encoders.state import build_transfer_graph_state, parse_query_graph
from model.policy.hierarchical_actor_critic import HACNetwork
from runtime.action_server import HierarchicalPolicyController
from scripts.reproduce.neurqo.enhanced_job import build_variant


pytest.importorskip("pglast")

CATALOG = {
    "tables": [{"table_name": "sales", "row_count": 1000}],
    "column_statistics": [
        {"table_name": "sales", "column_name": "amount", "data_type": "numeric",
         "n_distinct": 101, "histogram_bounds": "{0,20,60,100}"},
        {"table_name": "sales", "column_name": "city", "data_type": "text",
         "n_distinct": 4, "most_common_vals": '{"London","Berlin"}',
         "most_common_freqs": [0.50, 0.20], "null_frac": 0.10},
        {"table_name": "sales", "column_name": "purchase_day", "data_type": "date",
         "n_distinct": 31, "histogram_bounds": "{2024-01-01,2024-02-01}"},
    ],
}


def graph(sql, enabled=True):
    return build_transfer_graph_state(
        sql, parse_query_graph(sql), CatalogInfo(CATALOG),
        include_predicate_distribution=enabled,
    )[0]


def test_ranges_with_the_same_center_have_different_probability_mass():
    narrow = graph("SELECT * FROM sales s WHERE s.amount BETWEEN 20 AND 40")
    wide = graph("SELECT * FROM sales s WHERE s.amount BETWEEN 10 AND 50")
    assert narrow.predicate_summary.shape == (1, SUMMARY_DIM)
    assert narrow.predicate_tokens.shape[:2] == (1, BIN_COUNT)
    assert narrow.predicate_summary[0, 2] < wide.predicate_summary[0, 2]
    np.testing.assert_allclose(wide.predicate_tokens[0, :, 2].sum(),
                               wide.predicate_summary[0, 2])


def test_conjunctions_reverse_comparison_and_date_casts():
    full = graph("SELECT * FROM sales s WHERE DATE '2024-01-10' <= s.purchase_day "
                 "AND s.purchase_day < DATE '2024-01-20'")
    equivalent = graph("SELECT * FROM sales s WHERE s.purchase_day >= DATE '2024-01-10' "
                       "AND s.purchase_day < DATE '2024-01-20'")
    np.testing.assert_equal(full.predicate_summary, equivalent.predicate_summary)
    assert full.predicate_summary[0, 2] == pytest.approx(10 / 31)


def test_mcv_equality_and_unsupported_disjunction():
    query = "SELECT * FROM sales WHERE city IN ('London','Berlin','London')"
    supported = graph(query)
    assert supported.predicate_summary[0, 2] == pytest.approx(0.70)
    assert supported.predicate_summary[0, 3] == pytest.approx(0.70)
    any_graph = graph("SELECT * FROM sales WHERE city = ANY(ARRAY['London','Berlin'])")
    np.testing.assert_array_equal(supported.predicate_summary, any_graph.predicate_summary)
    assert graph("SELECT * FROM sales WHERE city = 'London' OR city = 'Berlin'").predicate_summary is None
    np.testing.assert_equal(graph(query, False).column_node_features,
                           supported.column_node_features)


@pytest.mark.parametrize("variant", ["predicate_summary", "predicate_distribution"])
def test_checkpoint_preserves_base_encoding_when_disabled(tmp_path, variant):
    from json import dumps

    device = torch.device("cpu")
    base = HACNetwork(enhanced_variant="batched_encoder")
    model = build_variant(base, variant, device)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(), "metadata": {
        "enhanced_variant": variant, "trained_heads": ["dec", "sched", "enum"]
    }}, checkpoint)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(dumps(CATALOG))
    controller = HierarchicalPolicyController(
        model_path=str(checkpoint), catalog_path=str(catalog), device="cpu", workload="job",
    )
    request = {"sql": "SELECT * FROM sales WHERE amount BETWEEN 5 AND 85", "base_rels": 3}
    state = controller._query_graph_state(request, "dec")
    assert state.query_graph.predicate_summary is not None
    assert controller._query_graph_state(request, "dec").cache_key == state.cache_key
    torch.testing.assert_close(controller._encode(state), base.encode_state_obj(state, device))
    torch.testing.assert_close(controller._encode(state, use_predicates=False),
                               base.encode_state_obj(state, device))


def test_checkpoint_interpolates_predicate_logits_by_phase(tmp_path):
    from json import dumps

    variant = "predicate_distribution"
    model = HACNetwork(enhanced_variant=variant)
    with torch.no_grad():
        model.encoder.graph_encoder.predicate_projection.weight.fill_(0.03)
    checkpoint = tmp_path / "enhanced_predicate.pt"
    torch.save({"model_state": model.state_dict(), "metadata": {
        "enhanced_variant": variant, "trained_heads": ["dec", "enum"],
        "predicate_head_scales": {"dec": 0, "enum": 0.5},
    }}, checkpoint)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(dumps(CATALOG))
    controller = HierarchicalPolicyController(
        model_path=str(checkpoint), catalog_path=str(catalog), workload="job",
    )
    request = {"sql": "SELECT * FROM sales WHERE amount BETWEEN 5 AND 85", "base_rels": 3}
    for phase, scale in (("dec", 0.0), ("enum", 0.5)):
        state = controller._query_graph_state(request, phase)
        with torch.no_grad():
            actor = getattr(controller._model, f"{phase}_actor")
            original = actor(controller._encode(state, use_predicates=False))
            enhanced = actor(controller._encode(state))
            actual, _ = controller._query_logits(phase, state)
        assert not torch.allclose(original, enhanced)
        torch.testing.assert_close(actual, original + scale * (enhanced - original))
