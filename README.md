# Skill-Guided SLM Demo

This repository demonstrates a simple idea:

1. Create a useful `SKILL.md`
2. Install it with a small `plugin.py install <skill>@<repo>` flow
3. Inject that skill into a small Hugging Face model
4. Benchmark whether the skill improves answers on harder coding tasks

The demo skill teaches algorithmic patterns such as monotonic deques and contribution-counting with monotonic stacks.

## What Is Included

- [agent.py](./agent.py): skill loading, validation, and Hugging Face model wrapper
- [plugin.py](./plugin.py): simple local repo/path skill installer
- [run_demo.py](./run_demo.py): benchmark harness for baseline vs skill-guided answers
- [demo_skill_repo](./demo_skill_repo): a sample repo that contains `coding-problem-solver`
- [tests](./tests): validation and benchmark tests

## Quick Start

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install the demo skill

```powershell
python plugin.py install coding-problem-solver@demo_skill_repo --force
python plugin.py list
```

### 3. Run the benchmark

```powershell
python run_demo.py --limit 2 --show-answers
```

Optional flags:

- `--json` prints machine-readable results
- `--disable-4bit` loads the model without 4-bit quantization
- `--model-name` overrides the default model ID

## Model

The default benchmark target is [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

The 4-bit path uses the Transformers + bitsandbytes quantization flow.

## Reproducibility

- The benchmark defaults to greedy decoding with `--temperature 0.0`.
- Answers are scored by:
  - checking whether the required reasoning sections are present
  - extracting the generated Python solution
  - running the function on unit tests

The evaluator intentionally runs generated code in a restricted subprocess and only allows a small subset of imports that are typical for algorithm problems.

## Fast Validation For A Fresh Clone

If you want to verify the repository before downloading model dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-test.txt
python -m unittest discover -s tests -p "test_*.py" -v
python plugin.py install coding-problem-solver@demo_skill_repo --force
python plugin.py list
```

## Platform Notes

- Linux or WSL is the recommended path for the 4-bit benchmark.
- Native Windows may require extra PyTorch or runtime troubleshooting depending on your local CUDA, driver, and DLL setup.
- If 4-bit loading fails on your machine, try `--disable-4bit` first to separate model-loading issues from the skill benchmark logic.

## Run Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## Current Scope

This is a research-style demo, not a hardened sandbox or production evaluation framework.

## License

This project is released under the MIT License. See [LICENSE](./LICENSE).

## Release Notes

- GitHub Actions runs the lightweight unit test suite on every push and pull request.
- For the headline 4-bit Qwen demo, verify on at least one clean Linux or WSL machine before announcing benchmark numbers publicly.
