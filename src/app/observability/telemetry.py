
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter,
)


def setup_telemetry():
    provider = TracerProvider(
        resource=Resource.create({
            "service.name": "my-python-service",
            "deployment.environment": "development",
        })
    )

    exporter = OTLPSpanExporter(
        endpoint="localhost:4317",
        insecure=True,
    )

    provider.add_span_processor(
        BatchSpanProcessor(exporter)
    )

    trace.set_tracer_provider(provider)
