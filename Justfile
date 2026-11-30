python := ".venv/bin/python"
data := "data"

pipeline:
    {{python}} -m pipeline.run --data-dir {{data}} --baseline models/HeyDittoNet-v3.keras

pipeline-app app_dir:
    {{python}} -m pipeline.run --data-dir {{data}} --baseline models/HeyDittoNet-v3.keras --app-dir {{app_dir}}

manifest:
    {{python}} -m pipeline.manifest --data-dir {{data}}

evaluate:
    {{python}} -m pipeline.evaluate --data-dir {{data}} --baseline models/HeyDittoNet-v3.keras

export app_dir="":
    {{python}} -m pipeline.export --data-dir {{data}} {{ if app_dir != "" { "--app-dir " + app_dir } else { "" } }}
