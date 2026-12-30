_prod-image:
    @terraform -chdir=terraform/environments/prod output -raw image_tag

build-api *flags:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ if flags != "--verbose" { "exec 3>&1; exec >/dev/null 2>&1" } else { "" } }}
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

    echo "Compiled Lambda package to api/build/lambda.zip" >&3

[arg("apply", long="apply", value="true")]
[arg("image-tag", long="image-tag")]
prod apply="false" image-tag="$(just deploy _prod-image)": build-api
    @terraform -chdir=terraform/environments/prod {{ if apply == "true" { "apply" } else { "plan" } }} \
               -var="image_tag={{ image-tag }}"
