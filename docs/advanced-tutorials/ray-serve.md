# Serving with Ray Serve

Ray Serve can host an EDS-NLP stream and keep the stream executor in charge of
batching and multiprocessing. This is useful when the same deployment should be
usable from HTTP and from Ray RPC.

Install the development dependency when working from the repository:

```console
uv add 'ray[serve]' 'protobuf<7' --dev
```

## Create a deployment

Compose the stream so that it receives and returns Python dictionaries. Use
EDS-NLP data converters at the serving boundary when the pipeline itself works
on spaCy documents.

```python
import edsnlp
import edsnlp.pipes as eds
from edsnlp.core.stream import Stream


nlp = edsnlp.blank("eds")
nlp.add_pipe(eds.normalizer())
nlp.add_pipe(eds.sentences())
nlp.add_pipe(
    eds.matcher(
        regex={"drug": ["doliprane", "paracetamol"]},
        attr="LOWER",
    )
)

stream = Stream().map_pipeline(nlp)

handle = stream.to_ray_serve(
    name="edsnlp",
    route_prefix="/process",
    input_converter="hf_text",
    input_converter_kwargs={"text_column": "text"},
    output_converter="omop",
    deployment_options={
        "num_replicas": "auto",
        "ray_actor_options": {"num_cpus": 4, "num_gpus": 1},
        "max_ongoing_requests": 64,
        "autoscaling_config": {
            "min_replicas": 1,
            "max_replicas": 8,
            "target_ongoing_requests": 32,
        },
    },
    executor_kwargs={
        "batch_wait_timeout": "auto",
        "max_batch_wait": 0.05,
    },
)
```

The deployment exposes one method for RPC:

```python
result = await handle.process.remote({"text": "Le patient prend du doliprane"})
```

The same deployment can receive one JSON item through HTTP:

```console
curl -X POST http://localhost:8000/process \
  -H 'content-type: application/json' \
  -d '{"text": "Le patient prend du doliprane"}'
```

## Processing resources

When the stream has no processing backend configured, Ray serving can infer a
multiprocessing backend from the Ray actor resources. For example, an actor with
`num_cpus=4` gets three CPU workers by default, leaving one CPU for the Ray
replica process. An actor with one GPU gets one GPU worker.

You can still call `stream.set_processing(...)` before `to_ray_serve(...)` when
you need explicit worker counts or devices.

Pass `run=False` when you need the Ray deployment object and want to call
`serve.run(...)` yourself.

Ray Serve batching is optional here. EDS-NLP executors already batch inside the
replica, so `batch_wait_timeout` and `max_batch_wait` stay in `executor_kwargs`.
