# FedAlign

FedAlign is a federated LLM alignment project using Flower, TinyLlama, LoRA, and adaptive update compression. The Research Studio runs locally and includes the recorded training and inference comparisons, experiment replay, and interactive workbenches.

## Run on your computer

Install [Python 3.11 or 3.12](https://www.python.org/downloads/), [Node.js 22 or 24](https://nodejs.org/), and [Git](https://git-scm.com/downloads). Clone the repository or extract the project ZIP. Open a terminal in the folder that contains `run_fedalign.py`.

```bash
python run_fedalign.py setup
python run_fedalign.py start
```

Use `python3` if that is your Python command, or `py -3.11` on Windows. Open [FedAlign Research Studio](http://127.0.0.1:8765/) after the terminal reports that Uvicorn is running. Keep the terminal open while using the app. Ctrl+C stops it. On later launches, use `start` again.

Setup installs the pinned dashboard dependencies, builds the frontend, and fetches and verifies the exact coordinator and privacy revisions from their upstream repositories. It needs internet access the first time. The local dashboard, approved evidence, and NumPy privacy workbenches work offline after setup. No API key is required.

## Optional model and simulation tools

```bash
python run_fedalign.py setup --ml
```

This adds the CPU PyTorch and Flower environment for the adaptive codec workbench and lightweight synthetic experiments. The package download is larger than the standard setup. Actual-model training also requires its pinned models and datasets in the local caches and depends on available resources. See [execution profiles](dashboard/M7-5-INTEGRATION.md) and the [Colab workflow](member2_llm/cloud/README_M7.md). The Playground uses bundled, verified model outputs.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Browser shows “Evidence API unavailable” | Keep `start` running and open the localhost URL above. [API readiness](http://127.0.0.1:8765/api/health) should return `"ready": true`. |
| Missing coordinator Git blob or privacy source | Rerun `python run_fedalign.py setup` with Git available and access to GitHub. It checks the upstream file hashes before enabling these features. |
| Port 8765 is in use | Use the existing instance if its health endpoint responds, or stop the process using the port before restarting. |
| Lightweight job or codec is unavailable | Run setup with `--ml`. For a blocked experiment, check its preflight report for the exact dependency, asset, or resource limit. |

[Dashboard developer guide](dashboard/README.md) · [Faculty demonstration](dashboard/DEMO_GUIDE.md) · [Member 2 backend](member2_llm/README.md)
