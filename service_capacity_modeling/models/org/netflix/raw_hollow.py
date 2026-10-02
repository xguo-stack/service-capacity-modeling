from typing import Any
from typing import Callable
from typing import Dict
from typing import Optional
from typing import Tuple

from pydantic import BaseModel
from pydantic import Field

from service_capacity_modeling.interface import Buffer
from service_capacity_modeling.interface import BufferComponent
from service_capacity_modeling.interface import Buffers
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityPlan
from service_capacity_modeling.interface import CapacityRequirement
from service_capacity_modeling.interface import certain_float
from service_capacity_modeling.interface import certain_int
from service_capacity_modeling.interface import ClusterCapacity
from service_capacity_modeling.interface import Clusters
from service_capacity_modeling.interface import DataShape
from service_capacity_modeling.interface import Drive
from service_capacity_modeling.interface import Instance
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import QueryPattern
from service_capacity_modeling.interface import RegionClusterCapacity
from service_capacity_modeling.interface import RegionContext
from service_capacity_modeling.interface import Requirements
from service_capacity_modeling.models import CapacityModel
from service_capacity_modeling.models.common import buffer_for_components

_BYTES_PER_GIB = 1024**3


class NflxRawHollowArguments(BaseModel):
    logkeeper_count: int = Field(default=5, description="Logkeepers per region")
    writer_count: int = Field(
        default=2, description="Writers per region: one leader and one standby"
    )
    producer_count: int = Field(default=1, description="Producers per region")
    explorer_count: int = Field(default=1, description="Explorers per region")
    min_cores: int = Field(default=2, description="Smallest node vCPU count")
    heap_fraction: float = Field(
        default=0.79, description="Share of node memory given to the JVM heap"
    )
    writer_dataset_copies: float = Field(
        default=2.0,
        description="Dataset copies the writer heap holds: the loaded dataset "
        "plus room to load the next version as a full snapshot",
    )
    writer_index_bytes_per_item: float = Field(
        default=20.0,
        description="Primary-key index bytes per item, counting the old and new "
        "index that both exist while the writer rebuilds it for a new version",
    )
    writer_pending_write_seconds: float = Field(
        default=600.0,
        description="Seconds of accepted writes the leader holds until a "
        "producer version includes them, sized to ride out a producer outage",
    )
    writer_jvm_base_gib: float = Field(
        default=0.5, description="Writer heap used independent of the dataset"
    )
    # Logkeeper, producer and explorer keep the DABP sizes they had before this
    # model (r6a.large, xlarge, 2xlarge, 4xlarge) as memory floors until each
    # role gets its own rule.
    logkeeper_memory_gib: float = Field(default=15.0)
    logkeeper_large_state_gib: float = Field(default=10.0)
    logkeeper_large_memory_gib: float = Field(default=30.0)
    producer_memory_gib: float = Field(default=60.0)
    producer_large_state_gib: float = Field(default=100.0)
    producer_large_memory_gib: float = Field(default=120.0)
    explorer_memory_gib: float = Field(default=15.0)
    explorer_large_state_gib: float = Field(default=100.0)
    explorer_large_memory_gib: float = Field(default=30.0)


def _raw_hollow_role_plan(
    role: str,
    *,
    instance: Instance,
    drive: Drive,
    desires: CapacityDesires,
    args: NflxRawHollowArguments,
) -> Optional[CapacityPlan]:
    if drive.name != "gp2":
        return None

    count: int = getattr(args, f"{role}_count")
    state_gib = desires.data_shape.estimated_state_size_gib.mid
    context: Dict[str, Any] = {"count": count}

    if role == "writer":
        # Each writer holds the whole dataset to check conditional writes,
        # rebuilds its primary-key index for every producer version, and the
        # leader keeps accepted writes until a producer version includes them.
        item_count = desires.data_shape.estimated_state_item_count
        dataset_gib = args.writer_dataset_copies * state_gib
        index_gib = (
            args.writer_index_bytes_per_item
            * (item_count.mid if item_count else 0)
            / _BYTES_PER_GIB
        )
        pending_writes_gib = (
            desires.query_pattern.estimated_write_per_second.mid
            * desires.query_pattern.estimated_mean_write_size_bytes.mid
            * args.writer_pending_write_seconds
            / _BYTES_PER_GIB
        )
        heap_gib = dataset_gib + index_gib + pending_writes_gib
        heap_gib += args.writer_jvm_base_gib
        memory_buffer = buffer_for_components(
            buffers=desires.buffers, components=[BufferComponent.memory]
        ).ratio
        needed_memory_gib = heap_gib * memory_buffer / args.heap_fraction
        context.update(
            dataset_gib=dataset_gib,
            index_gib=index_gib,
            pending_writes_gib=pending_writes_gib,
            heap_gib=heap_gib,
            memory_buffer=memory_buffer,
        )
    elif state_gib >= getattr(args, f"{role}_large_state_gib"):
        needed_memory_gib = getattr(args, f"{role}_large_memory_gib")
    else:
        needed_memory_gib = getattr(args, f"{role}_memory_gib")

    if instance.cpu < args.min_cores or instance.ram_gib < needed_memory_gib:
        return None

    cluster_type = f"rawhollow-{role}"
    cluster = RegionClusterCapacity(
        cluster_type=cluster_type, count=count, instance=instance
    )
    context.update(per_node_cores=args.min_cores, per_node_mem_gib=needed_memory_gib)
    return CapacityPlan(
        requirements=Requirements(
            regional=[
                CapacityRequirement(
                    requirement_type=cluster_type,
                    reference_shape=desires.reference_shape,
                    cpu_cores=certain_int(args.min_cores * count),
                    mem_gib=certain_float(needed_memory_gib * count),
                    context=context,
                )
            ],
            regrets=("spend", "mem"),
        ),
        candidate_clusters=Clusters(
            annual_costs={f"{cluster_type}.regional-clusters": cluster.annual_cost},
            regional=[cluster],
        ),
    )


def _raw_hollow_default_desires() -> CapacityDesires:
    return CapacityDesires(
        query_pattern=QueryPattern(
            estimated_write_per_second=Interval(
                low=1, mid=10, high=100, confidence=0.98
            ),
            estimated_mean_write_size_bytes=Interval(
                low=128, mid=1024, high=65536, confidence=0.95
            ),
        ),
        data_shape=DataShape(
            estimated_state_size_gib=Interval(low=0.1, mid=1, high=10, confidence=0.98),
        ),
        buffers=Buffers(
            desired={"memory": Buffer(ratio=1.5, components=[BufferComponent.memory])}
        ),
    )


class NflxRawHollowRoleCapacityModel(CapacityModel):
    @staticmethod
    def description() -> str:
        return "Netflix RawHollow Role Model"

    @staticmethod
    def extra_model_arguments_schema() -> Dict[str, Any]:
        return NflxRawHollowArguments.model_json_schema()

    @staticmethod
    def allowed_cloud_drives() -> Tuple[Optional[str], ...]:
        return ("gp2",)

    @staticmethod
    def same_cluster_topology_args(
        cluster: ClusterCapacity,
    ) -> Optional[Dict[str, Any]]:
        # Every role runs a fixed node count, so any instance that passes the
        # memory check runs the same topology.
        _ = cluster
        return {}

    @staticmethod
    def default_desires(
        user_desires: CapacityDesires, extra_model_arguments: Dict[str, Any]
    ) -> CapacityDesires:
        _ = (user_desires, extra_model_arguments)
        return _raw_hollow_default_desires()


class NflxRawHollowLogkeeperCapacityModel(NflxRawHollowRoleCapacityModel):
    @staticmethod
    def capacity_plan(
        instance: Instance,
        drive: Drive,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> Optional[CapacityPlan]:
        _ = context
        return _raw_hollow_role_plan(
            "logkeeper",
            instance=instance,
            drive=drive,
            desires=desires,
            args=NflxRawHollowArguments.model_validate(extra_model_arguments),
        )


class NflxRawHollowWriterCapacityModel(NflxRawHollowRoleCapacityModel):
    @staticmethod
    def capacity_plan(
        instance: Instance,
        drive: Drive,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> Optional[CapacityPlan]:
        _ = context
        return _raw_hollow_role_plan(
            "writer",
            instance=instance,
            drive=drive,
            desires=desires,
            args=NflxRawHollowArguments.model_validate(extra_model_arguments),
        )


class NflxRawHollowProducerCapacityModel(NflxRawHollowRoleCapacityModel):
    @staticmethod
    def capacity_plan(
        instance: Instance,
        drive: Drive,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> Optional[CapacityPlan]:
        _ = context
        return _raw_hollow_role_plan(
            "producer",
            instance=instance,
            drive=drive,
            desires=desires,
            args=NflxRawHollowArguments.model_validate(extra_model_arguments),
        )


class NflxRawHollowExplorerCapacityModel(NflxRawHollowRoleCapacityModel):
    @staticmethod
    def capacity_plan(
        instance: Instance,
        drive: Drive,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> Optional[CapacityPlan]:
        _ = context
        return _raw_hollow_role_plan(
            "explorer",
            instance=instance,
            drive=drive,
            desires=desires,
            args=NflxRawHollowArguments.model_validate(extra_model_arguments),
        )


class NflxRawHollowCapacityModel(CapacityModel):
    @staticmethod
    def capacity_plan(
        instance: Instance,
        drive: Drive,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> Optional[CapacityPlan]:
        _ = (instance, drive, context, desires, extra_model_arguments)
        return None

    @staticmethod
    def allowed_cloud_drives() -> Tuple[Optional[str], ...]:
        return (None,)

    @staticmethod
    def compose_with(
        user_desires: CapacityDesires, extra_model_arguments: Dict[str, Any]
    ) -> Tuple[Tuple[str, Callable[[CapacityDesires], CapacityDesires]], ...]:
        _ = (user_desires, extra_model_arguments)
        return (
            ("org.netflix.raw-hollow.logkeeper", lambda desires: desires),
            ("org.netflix.raw-hollow.writer", lambda desires: desires),
            ("org.netflix.raw-hollow.producer", lambda desires: desires),
            ("org.netflix.raw-hollow.explorer", lambda desires: desires),
        )

    @staticmethod
    def description() -> str:
        return "Netflix RawHollow Model"

    @staticmethod
    def default_desires(
        user_desires: CapacityDesires, extra_model_arguments: Dict[str, Any]
    ) -> CapacityDesires:
        _ = (user_desires, extra_model_arguments)
        return _raw_hollow_default_desires()

    @staticmethod
    def extra_model_arguments_schema() -> Dict[str, Any]:
        return NflxRawHollowArguments.model_json_schema()


nflx_raw_hollow_capacity_model = NflxRawHollowCapacityModel()
nflx_raw_hollow_logkeeper_capacity_model = NflxRawHollowLogkeeperCapacityModel()
nflx_raw_hollow_writer_capacity_model = NflxRawHollowWriterCapacityModel()
nflx_raw_hollow_producer_capacity_model = NflxRawHollowProducerCapacityModel()
nflx_raw_hollow_explorer_capacity_model = NflxRawHollowExplorerCapacityModel()
