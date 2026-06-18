import ray
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from ray import serve

import edsnlp
from edsnlp.core.stream import Stream
from edsnlp.processing.eds_relai import to_batched_udf


def note_to_omop(note_id, note_text):
    return {
        "note_id": note_id,
        "note_text": note_text,
        "entities": [],
    }


entity_schema = T.ArrayType(
    T.StructType(
        [
            T.StructField("note_id", T.StringType()),
            T.StructField("start", T.IntegerType()),
            T.StructField("end", T.IntegerType()),
            T.StructField("label", T.StringType()),
            T.StructField("lexical_variant", T.StringType()),
            T.StructField("span_type", T.StringType()),
        ]
    )
)


def main():
    ray.init(namespace="serve", include_dashboard=False, log_to_driver=False)
    try:
        serve.shutdown()
    except Exception:
        pass

    nlp = edsnlp.load("eds_pseudo_public")
    stream = Stream().map_pipeline(nlp)
    handle = stream.to_ray_serve(
        name="eds_pseudo_public",
        route_prefix="/process",
        input_converter="omop",
        input_converter_kwargs={"nlp": nlp},
        output_converter="ents",
        infer_processing=False,
        executor_kwargs={"batch_wait_timeout": "auto", "max_batch_wait": 0.05},
        deployment_options={"ray_actor_options": {"num_cpus": 1}},
        http_options={
            # "host": "127.0.0.1",
            # "port": 8001,
            # "root_url": "http://127.0.0.1:8001",
        },
    )
    model_udf = to_batched_udf(
        handle,
        note_to_omop,
        output_dtypes=entity_schema,
        concurrency=8,
    )

    spark = (
        SparkSession.builder.master("local[2]")
        .appName("eds-relai-demo")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    notes = spark.createDataFrame(
        [
            ("note-1", "Le patient Jean Dupont est ne le 12/03/1980."),
            ("note-2", "Mme Marie Martin vit au 3 avenue Victor Hugo."),
            ("note-3", "Contactez Paul Durand au 06 12 34 56 78."),
        ],
        schema=["note_id", "note_text"],
    )

    entities = notes.select(
        F.explode(model_udf(F.col("note_id"), F.col("note_text"))).alias("entity"),
    ).select("entity.*")

    entities.show(truncate=False)
    print("Entity count:", entities.count())
    print("Endpoint:", model_udf.endpoint)


if __name__ == "__main__":
    main()
