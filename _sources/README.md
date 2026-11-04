# LLM Notebook

This project uses [uv](https://docs.astral.sh/uv/) for Python dependency
management. `uv.lock` is committed so collaborators resolve the same package
versions.

```bash
# Install the locked environment
uv sync

# Run the example
uv run python main.py
```

Dependencies are declared in `pyproject.toml`. PyTorch is sourced from the
CPU-only PyTorch index; CUDA drivers and toolkits remain host-managed.
