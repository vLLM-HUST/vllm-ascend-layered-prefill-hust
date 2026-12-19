# Layered Prefill for vLLM Ascend

This opt-in extension provides stage partitioning and request metadata for layered prefill. The HUST integration is separate from the MIT-licensed upstream project.

**Status: stage partitioning, request metadata, model-adapter declarations, and MoE cursor logic are installable and tested; vLLM Ascend attachment remains blocked until `HOST_CONTRACT.md` is implemented.**

Source migrations must preserve authorship, license notices, tests, constraints, and evidence.

## Extension framework

Extension ID: `org.vllm-hust.layered-prefill`

This repository follows the vLLM-HUST Extension Template. The current package
is deliberately `import_only`: it can be built, installed, discovered, and
inspected, but Extension Manager must refuse enablement until host integration,
compatibility evidence, and tests are in place.

```bash
python -m pip install "vllm-hust-ext @ git+https://github.com/vLLM-HUST/extension-manager.git@main"
python -m pip install -e ".[test]"
vllm-hust-ext extension inspect org.vllm-hust.layered-prefill
vllm-hust-ext extension check org.vllm-hust.layered-prefill
pytest -q
```

The static Manifest 0.2 descriptor lives inside the Python distribution under
`src/`. Installation alone changes no vLLM behavior.

## Evidence scope

Performance results apply only to the tested workloads and configurations.
