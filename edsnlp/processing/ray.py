from __future__ import annotations

from typing import Any, Callable, Optional, Union

from edsnlp.core.stream import MapOp, Stream
from edsnlp.data.converters import get_dict2doc_converter, get_doc2dict_converter


def infer_stream_processing(stream: Stream, deployment_options: dict) -> Stream:
    ray_actor_options = deployment_options.get("ray_actor_options") or {}

    resources = {}
    try:
        import ray

        resources = ray.get_runtime_context().get_assigned_resources()
    except Exception:  # pragma: no cover
        pass

    num_cpus = resources.get("CPU", ray_actor_options.get("num_cpus"))
    num_gpus = resources.get("GPU", ray_actor_options.get("num_gpus"))
    kwargs = {}

    if stream.num_cpu_workers is None and num_cpus is not None:
        kwargs["num_cpu_workers"] = max(1, int(num_cpus) - 1)

    if stream.num_gpu_workers is None and num_gpus is not None:
        if float(num_gpus).is_integer() and int(num_gpus) >= 1:
            kwargs["num_gpu_workers"] = int(num_gpus)

    if stream.backend is None and kwargs:
        kwargs["backend"] = "multiprocessing"

    return stream.set_processing(**kwargs) if kwargs else stream


def build_serving_stream(
    stream: Stream,
    *,
    input_converter: Optional[Union[str, Callable, list, tuple]] = None,
    input_converter_kwargs: Optional[dict] = None,
    output_converter: Optional[Union[str, Callable]] = None,
    output_converter_kwargs: Optional[dict] = None,
    deployment_options: Optional[dict] = None,
    infer_processing_from_ray: bool = True,
) -> Stream:
    serving_stream = stream
    input_converters = (
        []
        if input_converter is None
        else list(input_converter)
        if isinstance(input_converter, (list, tuple))
        else [input_converter]
    )
    if input_converters:
        kwargs = dict(input_converter_kwargs or {})
        ops = []
        for converter in input_converters:
            converter, kwargs = get_dict2doc_converter(converter, kwargs)
            ops.append(MapOp(converter, kwargs))
        serving_stream = Stream(
            reader=stream.reader,
            writer=stream.writer,
            ops=[*ops, *stream.ops],
            config=stream.config,
        )

    if output_converter is not None:
        kwargs = dict(output_converter_kwargs or {})
        converter, kwargs = get_doc2dict_converter(output_converter, kwargs)
        serving_stream = serving_stream.map(converter, kwargs=kwargs)

    if infer_processing_from_ray:
        serving_stream = infer_stream_processing(
            serving_stream,
            deployment_options or {},
        )

    return serving_stream


def to_ray_serve(
    stream: Stream,
    *,
    name: str = "default",
    route_prefix: Optional[str] = "/",
    input_converter: Optional[Union[str, Callable, list, tuple]] = None,
    input_converter_kwargs: Optional[dict] = None,
    output_converter: Optional[Union[str, Callable]] = None,
    output_converter_kwargs: Optional[dict] = None,
    executor_kwargs: Optional[dict] = None,
    deployment_options: Optional[dict] = None,
    infer_processing: bool = True,
    run: bool = True,
    start: bool = True,
    proxy_location=None,
    http_options: Optional[dict] = None,
    grpc_options: Optional[dict] = None,
    logging_config: Optional[dict] = None,
):
    from ray import serve
    from starlette.requests import Request

    executor_kwargs = dict(executor_kwargs or {})
    deployment_options = dict(deployment_options or {})

    @serve.deployment(**deployment_options)
    class StreamDeployment:
        def __init__(self):
            serving_stream = build_serving_stream(
                stream,
                input_converter=input_converter,
                input_converter_kwargs=input_converter_kwargs,
                output_converter=output_converter,
                output_converter_kwargs=output_converter_kwargs,
                deployment_options=deployment_options,
                infer_processing_from_ray=infer_processing,
            )
            self.executor = serving_stream.executor(**executor_kwargs)

        async def process(self, item: Any) -> Any:
            return await self.executor.submit(item)

        async def __call__(self, request: Request) -> Any:
            return await self.process(await request.json())

    if not run:
        return StreamDeployment

    if start:
        serve.start(
            proxy_location=proxy_location,
            http_options=http_options,
            grpc_options=grpc_options,
            logging_config=logging_config,
        )

    return serve.run(
        StreamDeployment.bind(),
        name=name,
        route_prefix=route_prefix,
        logging_config=logging_config,
    )
