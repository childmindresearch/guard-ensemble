build-api:
    #!/usr/bin/env bash
    set -euo pipefail
    rm -rf api/build
    mkdir -p api/build/package

    uv export --frozen --no-dev --no-editable --no-emit-workspace \
      --package assessment-api -o api/requirements.txt

    uv pip install -r api/requirements.txt \
      --target api/build/package \
      --python-platform x86_64-manylinux2014 \
      --python 3.14 \
      --no-compile-bytecode

    cp -r core/src/guard_ensemble_core api/build/package/
    cp -r api/src/assessment_api api/build/package/

    (cd api/build/package && zip -qr ../lambda.zip . -x '*/__pycache__/*')

deploy-api: build-api
    terraform -chdir=terraform/environments/dev apply

fetch-risk:
    @bun run ./scripts/remote/fetch-risk.ts
