# Contributing

Read `docs/architecture.md` before adding components. Start with a small scientific
use case and specify the component's inputs, outputs, failure modes and conventions.

Use standard Python naming: lowercase `snake_case` modules, `PascalCase` classes,
four-space indentation, public type annotations and concise Google-style docstrings.
Ruff checks imports and common errors and formats code at 100 columns. Prefer
composition and small typed protocols over large inheritance trees.

Place code in its domain. Framework imports belong in adapters; CLI prompts belong
in `cli/`; file parsing belongs in `io/`. Avoid a catch-all `utils/` package. Add a
module when it has a cohesive responsibility, rather than one file for every class.

Before proposing changes, run Ruff and tests relevant to the behavior. New numerical
features need reference checks and documented tolerances. Document optional
dependencies, supported versions and any conversion that loses information.

Use short imperative commit subjects. Keep pull requests focused, explain the
scientific motivation, list validation and link the relevant issue or design decision.

Once the public repository opens, use its GitHub issues and pull requests for
discussion and proposed changes. Maintainers decide when a change is released.
