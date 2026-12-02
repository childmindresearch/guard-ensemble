build-api:
    #!/usr/bin/env bash
    set -euo pipefail
    cd api
    uv export --frozen --no-dev --no-editable --no-emit-project -o requirements.txt
    uv pip install -r requirements.txt \
      --target build/package \
      --python-platform x86_64-manylinux2014 \
      --python 3.14 \
      --no-compile-bytecode
    cp -r src/assessment_api build/package/
    (cd build/package && zip -qr ../lambda.zip .)

deploy-api: build-api
    terraform -chdir=terraform/environments/dev apply

fetch-risk:
    @bun run ./scripts/remote/fetch-risk.ts
