import pytest

from edsnlp.core.stream import Stream
from edsnlp.processing.ray import build_serving_stream


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def ray_serve():
    ray = pytest.importorskip("ray")
    from ray import serve
    from ray.serve.config import ProxyLocation

    if ray.is_initialized():
        ray.shutdown()
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        ignore_reinit_error=True,
        log_to_driver=False,
    )
    serve.start(proxy_location=ProxyLocation.Disabled)
    try:
        yield serve
    finally:
        serve.shutdown()
        ray.shutdown()


def test_ray_processing_inference_from_deployment_options():
    stream = Stream()
    serving_stream = build_serving_stream(
        stream,
        deployment_options={"ray_actor_options": {"num_cpus": 2}},
    )

    assert serving_stream.backend == "multiprocessing"
    assert serving_stream.num_cpu_workers == 1


@pytest.mark.anyio
async def test_ray_serve_handle_process_remote(ray_serve):
    def uppercase_item(item):
        return {"text": item["text"].upper()}

    stream = Stream().map(uppercase_item)
    Deployment = stream.to_ray_serve(
        deployment_options={"ray_actor_options": {"num_cpus": 1}},
        infer_processing=False,
        run=False,
    )

    handle = ray_serve.run(
        Deployment.bind(),
        name="edsnlp_ray_handle_test",
        route_prefix=None,
    )

    assert await handle.process.remote({"text": "doliprane"}) == {"text": "DOLIPRANE"}


@pytest.mark.anyio
async def test_ray_serve_convenience_returns_handle(ray_serve):
    def uppercase_item(item):
        return {"text": item["text"].upper()}

    stream = Stream().map(uppercase_item)
    handle = stream.to_ray_serve(
        name="edsnlp_ray_convenience_test",
        route_prefix=None,
        deployment_options={"ray_actor_options": {"num_cpus": 1}},
        infer_processing=False,
        start=False,
    )

    assert await handle.process.remote({"text": "doliprane"}) == {"text": "DOLIPRANE"}


@pytest.mark.anyio
async def test_ray_serve_applies_converters(ray_serve):
    def append_suffix(item, suffix=""):
        return {"text": item["text"] + suffix}

    def input_converter(item, suffix=""):
        return {"text": item["text"].upper() + suffix}

    def output_converter(item, prefix=""):
        return {"text": prefix + item["text"]}

    stream = Stream().map(append_suffix, kwargs={"suffix": "!"})
    Deployment = stream.to_ray_serve(
        input_converter=input_converter,
        input_converter_kwargs={"suffix": "?"},
        output_converter=output_converter,
        output_converter_kwargs={"prefix": "ok:"},
        deployment_options={"ray_actor_options": {"num_cpus": 1}},
        infer_processing=False,
        run=False,
    )

    handle = ray_serve.run(
        Deployment.bind(),
        name="edsnlp_ray_converter_test",
        route_prefix=None,
    )

    assert await handle.process.remote({"text": "doliprane"}) == {
        "text": "ok:DOLIPRANE?!"
    }
