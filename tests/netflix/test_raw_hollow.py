from typing import Any
from typing import Dict
from typing import Optional
from typing import Sequence

import pytest

from service_capacity_modeling.capacity_planner import planner
from service_capacity_modeling.interface import Buffer
from service_capacity_modeling.interface import BufferComponent
from service_capacity_modeling.interface import Buffers
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityPlan
from service_capacity_modeling.interface import certain_float
from service_capacity_modeling.interface import certain_int
from service_capacity_modeling.interface import DataShape
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import QueryPattern

GIB = 1024**3
ROLE_COUNTS = {
    "rawhollow-logkeeper": 5,
    "rawhollow-writer": 2,
    "rawhollow-producer": 1,
    "rawhollow-explorer": 1,
}


def _desires(
    state_size_gib: float,
    item_count: int = 0,
    writes_per_second: int = 10,
    write_size_bytes: int = 512,
    buffers: Optional[Buffers] = None,
) -> CapacityDesires:
    desires = CapacityDesires(
        query_pattern=QueryPattern(
            estimated_write_per_second=certain_int(writes_per_second),
            estimated_mean_write_size_bytes=certain_int(write_size_bytes),
        ),
        data_shape=DataShape(
            estimated_state_size_gib=certain_float(state_size_gib),
            estimated_state_item_count=certain_int(item_count),
        ),
    )
    if buffers is not None:
        desires.buffers = buffers
    return desires


def _plan(
    desires: CapacityDesires,
    extra_model_arguments: Optional[Dict[str, Any]] = None,
    instance_families: Optional[Sequence[str]] = ("r6a",),
) -> CapacityPlan:
    plans = planner.plan_certain(
        model_name="org.netflix.raw-hollow",
        region="us-east-1",
        desires=desires,
        extra_model_arguments=extra_model_arguments or {},
        instance_families=list(instance_families) if instance_families else None,
    )
    assert plans
    return plans[0]


def _instances(plan: CapacityPlan) -> Dict[str, str]:
    return {c.cluster_type: c.instance.name for c in plan.candidate_clusters.regional}


def test_raw_hollow_models_are_registered():
    assert {
        "org.netflix.raw-hollow",
        "org.netflix.raw-hollow.logkeeper",
        "org.netflix.raw-hollow.writer",
        "org.netflix.raw-hollow.producer",
        "org.netflix.raw-hollow.explorer",
    } <= planner.models.keys()


def test_raw_hollow_writer_memory_follows_formula():
    plan = _plan(_desires(5.12, item_count=10_000_000))

    writer = next(
        r
        for r in plan.requirements.regional
        if r.requirement_type == "rawhollow-writer"
    )
    # (2D + 20N + W*B*600 + 0.5 GiB) * memory buffer / heap fraction
    heap_gib = 2 * 5.12 + 20 * 10_000_000 / GIB + 10 * 512 * 600 / GIB + 0.5
    assert writer.context["heap_gib"] == pytest.approx(heap_gib)
    assert writer.context["per_node_mem_gib"] == pytest.approx(heap_gib * 1.5 / 0.79)
    assert _instances(plan)["rawhollow-writer"] == "r6a.xlarge"
    assert {c.cluster_type: c.count for c in plan.candidate_clusters.regional} == (
        ROLE_COUNTS
    )


@pytest.mark.parametrize(
    "state_size_gib,expected_writer",
    [(1, "r6a.large"), (5.12, "r6a.xlarge"), (9, "r6a.2xlarge")],
)
def test_raw_hollow_writer_scales_with_state_size(
    state_size_gib: float, expected_writer: str
):
    plan = _plan(_desires(state_size_gib))

    assert _instances(plan)["rawhollow-writer"] == expected_writer


@pytest.mark.parametrize(
    "state_size_gib,expected_instances",
    [
        (
            9,
            {
                "rawhollow-logkeeper": "r6a.large",
                "rawhollow-producer": "r6a.2xlarge",
                "rawhollow-explorer": "r6a.large",
            },
        ),
        (
            10,
            {
                "rawhollow-logkeeper": "r6a.xlarge",
                "rawhollow-producer": "r6a.2xlarge",
                "rawhollow-explorer": "r6a.large",
            },
        ),
        (
            100,
            {
                "rawhollow-logkeeper": "r6a.xlarge",
                "rawhollow-producer": "r6a.4xlarge",
                "rawhollow-explorer": "r6a.xlarge",
            },
        ),
    ],
)
def test_raw_hollow_other_roles_keep_existing_sizes(
    state_size_gib: float, expected_instances: Dict[str, str]
):
    instances = _instances(_plan(_desires(state_size_gib)))

    assert {role: instances[role] for role in expected_instances} == (
        expected_instances
    )


def test_raw_hollow_writer_terms_are_tunable():
    desires = _desires(9)
    assert _instances(_plan(desires))["rawhollow-writer"] == "r6a.2xlarge"

    tuned = _plan(desires, {"writer_dataset_copies": 1.0, "heap_fraction": 1.0})

    # (9 + 0.5) * 1.5 = 14.3 GiB fits r6a.large
    assert _instances(tuned)["rawhollow-writer"] == "r6a.large"


def test_raw_hollow_writer_uses_requested_memory_buffer():
    no_headroom = Buffers(
        desired={"memory": Buffer(ratio=1.0, components=[BufferComponent.memory])}
    )

    plan = _plan(_desires(5.12, buffers=no_headroom))

    # (10.24 + 0.5) / 0.79 = 13.6 GiB fits r6a.large
    assert _instances(plan)["rawhollow-writer"] == "r6a.large"


def test_raw_hollow_roles_list_alternative_instances():
    plan = _plan(_desires(5.12), instance_families=None)

    writer = next(
        c
        for c in plan.candidate_clusters.regional
        if c.cluster_type == "rawhollow-writer"
    )
    assert writer.alternative_instances
    assert all(
        alternative.family != writer.instance.family
        and alternative.ram_gib >= 20
        and alternative.cpu >= 2
        for alternative in writer.alternative_instances
    )


def test_raw_hollow_uncertain_plan_composes_all_roles():
    def estimate(mid: float) -> Interval:
        return Interval(low=mid * 0.1, mid=mid, high=mid * 10, confidence=0.98)

    desires = CapacityDesires(
        query_pattern=QueryPattern(
            estimated_write_per_second=estimate(10),
            estimated_mean_write_size_bytes=estimate(512),
        ),
        data_shape=DataShape(estimated_state_size_gib=estimate(5)),
    )

    plan = planner.plan(
        model_name="org.netflix.raw-hollow",
        region="us-east-1",
        desires=desires,
        simulations=16,
        instance_families=["r6a"],
    ).least_regret[0]

    assert {c.cluster_type: c.count for c in plan.candidate_clusters.regional} == (
        ROLE_COUNTS
    )
