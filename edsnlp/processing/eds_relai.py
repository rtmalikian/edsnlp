from __future__ import annotations

import asyncio
from typing import Callable, Optional


def ray_serve_http_url(handle, url: Optional[str] = None) -> str:
    if url is not None:
        return url

    app_name = getattr(handle, "app_name", None)
    if app_name is None:
        raise ValueError("Expected a Ray Serve handle with an app_name")

    import ray.serve.context as serve_context

    client = serve_context._get_global_client()
    details = client.get_serve_details()
    app = details["applications"][app_name]
    route_prefix = app["route_prefix"] or ""
    http_options = details.get("http_options") or {}
    root_url = http_options.get("root_url") or getattr(
        client.http_config,
        "root_url",
        "",
    )

    if root_url:
        return root_url.rstrip("/") + route_prefix

    root_path = http_options.get("root_path") or getattr(
        client.http_config,
        "root_path",
        "",
    )
    target_groups = details.get("target_groups") or []
    targets = [
        target
        for group in target_groups
        if str(group.get("protocol", "HTTP")).endswith("HTTP")
        for target in group.get("targets", [])
    ]
    if targets:
        target = targets[0]
        return f"http://{target['ip']}:{target['port']}{root_path}{route_prefix}"

    proxies = list((details.get("proxies") or {}).values())
    host = (http_options.get("host") or getattr(client.http_config, "host", "")).strip()
    if host in ("", "0.0.0.0", "::", "127.0.0.1") and proxies:
        host = proxies[0]["node_ip"]
    port = http_options.get("port") or getattr(client.http_config, "port", 8000)
    return f"http://{host}:{port}{root_path}{route_prefix}"


def to_batched_udf(
    ray_object,
    input_factory: Callable,
    *,
    input_dtypes=None,
    output_dtypes=None,
    url: Optional[str] = None,
    timeout: float = 30.0,
    concurrency: int = 32,
):
    if output_dtypes is None:
        raise ValueError("output_dtypes is required")

    import pandas as pd
    from pyspark.sql.functions import pandas_udf

    endpoint = ray_serve_http_url(ray_object, url=url)

    @pandas_udf(output_dtypes)
    def process_batch(*columns):
        import httpx

        rows = zip(*(column.tolist() for column in columns))
        payloads = [input_factory(*row) for row in rows]
        if not payloads:
            return pd.Series([], dtype=object)

        async def send_batch():
            limits = httpx.Limits(max_connections=concurrency)
            async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
                semaphore = asyncio.Semaphore(concurrency)

                async def send_one(payload):
                    async with semaphore:
                        response = await client.post(endpoint, json=payload)
                        response.raise_for_status()
                        return response.json()

                return await asyncio.gather(
                    *(send_one(payload) for payload in payloads)
                )

        return pd.Series(asyncio.run(send_batch()))

    process_batch.endpoint = endpoint
    process_batch.input_dtypes = input_dtypes
    return process_batch
