#!/usr/bin/env bash
# Run after loading the five local images into the shopsense kind cluster.
set -euo pipefail
cd "$(dirname "$0")/.."
k() { kubectl --context kind-shopsense "$@"; }

k apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.14.3/deploy/static/provider/kind/deploy.yaml
for service in forecast clip sentiment resnet ui; do
  k apply -f "k8s/$service.yaml"
done
k -n ingress-nginx rollout status deployment/ingress-nginx-controller --timeout=240s
k wait --for=condition=available deployment --all --timeout=300s

# A Ready controller can precede routing to the admission webhook on a fresh cluster.
ingresses=(-f k8s/ingress.yaml -f k8s/ui-ingress.yaml)
for attempt in {1..12}; do
  if k apply --dry-run=server "${ingresses[@]}"; then
    k apply "${ingresses[@]}"
    curl -fsS --retry 12 --retry-delay 3 --retry-all-errors http://127.0.0.1:8080/clip/health
    exit 0
  fi
  sleep 3
done
echo "Ingress validation failed. Check the errors above." >&2
exit 1
