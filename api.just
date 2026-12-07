tf_dir := justfile_directory() / "terraform" / "environments" / "prod"

export ASSESSMENT_API_URL := shell('terraform -chdir="$1" output -raw assessment_api_url', tf_dir)
export DASHBOARD_ROLE_ARN := shell('terraform -chdir="$1" output -raw dashboard_role_arn', tf_dir)

fetch path:
    @bun run ./scripts/remote/fetch-api.ts {{ path }}
