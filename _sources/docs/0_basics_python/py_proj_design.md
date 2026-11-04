

# Python Project Development Guidelines

## 1. General Principles

Build clean, modular, maintainable Python projects using **uv**.

- Follow standard Python conventions and best practices.
- Prefer simplicity, readability, and explicit dependencies.
- Separate reusable business logic from application execution.
- Avoid unnecessary abstractions, excessive files, and premature architectural complexity.
- Maintain these conventions when implementing new features or refactoring existing code.

## 2. Project Structure

Use the following project layout:

```text
my-project/
├── .python-version
├── pyproject.toml
├── uv.lock
├── README.md
├── app/
│   ├── __init__.py
│   └── main.py
├── src/
│   └── package_name/
│       ├── __init__.py
│       ├── module_a.py
│       ├── module_b.py
│       └── subpackage/
│           ├── __init__.py
│           └── module_c.py
└── tests/
    └── test_module_a.py
```

- `src/package_name/`: Reusable functions, classes, and business logic.
- `app/`: Application entry points and execution orchestration.
- `tests/`: Automated tests.
- Prefer one top-level package with subpackages organized by responsibility.
- Create new modules and subpackages only when justified by functionality.
- Keep application entry points outside the reusable package.

## 3. Module Imports

- Use **explicit absolute imports** throughout the project.
- Import functions and classes directly from their defining modules.
- Do not rely on the current working directory for package resolution.
- Do not modify `sys.path` or use `PYTHONPATH` workarounds.
- Avoid wildcard imports and circular dependencies.
- Use `__init__.py` for package initialization and intentional public API exports, not as a mandatory import intermediary.

Example:

```python
# src/package_name/module_a.py
from package_name.module_b import helper_function

def main_function():
    return helper_function()
```

## 4. Environment and Dependency Management

Use **uv exclusively** for Python environment and dependency management.

- Pin Python 3.11 using `.python-version`, unless otherwise specified.
- Declare dependencies in `pyproject.toml`.
- Commit `uv.lock` for reproducibility.
- Configure a build backend that supports the `src/` layout.
- Ensure the local package is installed in editable mode during development.
- Do not use `pip`, `conda`, or manually managed `PYTHONPATH` unless explicitly requested.

Standard commands:

```bash
uv init --lib --build-backend setuptools --name package-name
uv python pin 3.11
uv add <dependency>
uv add --dev pytest ruff
uv sync
```

Initialize the project only once. For existing projects, preserve the current configuration and modify it as needed.

## 5. Application Entry Points

Use `app/main.py` as the default application entry point.

- Define a `main()` function.
- Import and orchestrate functions from `src/package_name/`.
- Keep business logic inside the reusable package.
- Avoid side effects when importing modules.
- Use the standard `if __name__ == "__main__":` guard.

Example:

```python
# app/main.py
from package_name.module_a import main_function

def main():
    result = main_function()
    print(result)

if __name__ == "__main__":
    main()
```

Run applications from the project root:

```bash
uv run python -m app.main
```

For additional entry points, create appropriately named modules under `app/` and run them using `python -m`.

## 6. Testing and Code Quality

- Write tests in `tests/` using pytest.
- Test reusable functions independently of application entry points.
- Add or update tests when implementing or modifying functionality.
- Use type hints for public functions and important interfaces.
- Use Ruff for linting.
- Ensure the project can be imported, tested, and executed without path hacks.

Standard commands:

```bash
uv run pytest
uv run ruff check .
```

## 7. Development Workflow

Follow this workflow for new projects:

1. **Define requirements** — Identify goals, expected behavior, inputs, and outputs.
2. **Initialize the project** — Set up uv, Python version, project structure, and dependencies.
3. **Design the architecture** — Identify modules, responsibilities, function interfaces, and dependencies.
4. **Implement core functionality** — Write reusable code inside `src/package_name/`.
5. **Test functionality** — Write and execute unit tests incrementally.
6. **Implement entry points** — Integrate functionality through `app/main.py`.
7. **Validate** — Run tests, linting, and application execution.
8. **Maintain and iterate** — Extend modules, update dependencies, and preserve architectural consistency.

For existing projects, adapt the workflow without unnecessarily restructuring working code.

## 8. Architectural Boundaries

Maintain a clear dependency direction:

```text
app/  →  src/package_name/
tests/ → src/package_name/
```

- Application entry points depend on reusable package code.
- Reusable package code must not depend on `app/`.
- Tests should primarily import and test reusable package code.
- Internal modules may depend on one another through explicit imports.
- Prefer extracting shared functionality into dedicated modules rather than introducing circular imports.

## 9. Implementation Expectations

When developing or modifying the project:

- Inspect the existing structure before creating files.
- Explain significant architectural changes before implementing them.
- Reuse existing modules when appropriate.
- Avoid duplicating functionality.
- Keep functions focused and modules cohesive.
- Update tests and documentation when behavior changes.
- Verify that `uv sync`, `uv run pytest`, and the application entry point work correctly.
- Never introduce import-path workarounds to compensate for incorrect package configuration.

**Core principle:** Separate reusable package logic from application execution, use explicit absolute imports, manage the environment with uv, and run applications through module-based entry points.















# Python Special Methods (Dunder Methods)

| Trigger / Syntax            | Special Method                     |
| --------------------------- | ---------------------------------- |
| `obj = MyClass()`         | `__init__`（对象创建初始化阶段） |
| `obj()`                   | `obj.__call__()`                 |
| `len(obj)`                | `obj.__len__()`                  |
| `obj + other`             | `obj.__add__(other)`             |
| `obj == other`            | `obj.__eq__(other)`              |
| `obj[key]`                | `obj.__getitem__(key)`           |
| `obj[key] = value`        | `obj.__setitem__(key, value)`    |
| `for item in obj`         | `obj.__iter__()`                 |
| `with obj:`               | `__enter__()`和`__exit__()`    |
| `print(obj)`/`str(obj)` | `__str__()`                      |
