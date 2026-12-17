# AWS Machine Learning Engineer Academy

An installable, terminal-based training platform for the **AWS Certified Machine Learning Engineer – Associate** exam. It targets **MLA-C02** and keeps all of the MLA-C01 depth. Everything runs from one command, `aws-ml-course`:

- **38 lessons**, each with the same 16 sections (from objectives to official references)
- **17 hands-on labs** that run locally on synthetic data
- **5 capstone projects** built on one fraud-detection platform
- **136-question bank** with quizzes, domain exams and a 65-question timed practice exam
- **Progress, history, weak areas and an explained readiness score**, stored in SQLite

The course works fully offline with no AWS account, no API key and no Claude subscription. AWS steps are optional, clearly marked, and run only when you choose them and type a confirmation.

> Unofficial training material. It is not affiliated with or endorsed by Amazon Web Services. The practice questions are written for this course and are not real exam questions.

## Install

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ashadjohnson/aws-ml.git
cd aws-ml
uv sync
uv pip install -e .
uv run aws-ml-course            # dashboard and menu
```

The dashboard shows a menu numbered 1–8. Each option maps to a command below. Run `aws-ml-course doctor` to check Python, packages, course content, the database, AWS credentials, Terraform and the optional Claude CLI.

Optional extras are installed only when you need them:

```bash
uv sync --extra sagemaker    # SageMaker Python SDK v2, for the [Advanced] SageMaker steps
uv sync --extra xgboost      # local XGBoost
```

## Commands

| Command | What it does |
|---|---|
| `start` | Course overview, how it works, and your first lesson |
| `syllabus` | Full syllabus mapped to exam task statements, with your status |
| `modules` | Modules with completion per module |
| `lesson [ID]` / `next` / `resume` | Read a lesson section by section; continue where you stopped |
| `labs` / `lab [ID]` | List labs; open one. `lab run`, `lab validate`, `lab cleanup` (add `--aws` for AWS steps) |
| `projects` / `project [ID]` | The five capstones, with the same run, validate and cleanup commands |
| `quiz [D1]` | Quiz on a domain, task, topic or lesson, with feedback after every answer |
| `exam` / `exam --full` | Domain exam, or the 65-question, 130-minute practice exam (answers only after you submit) |
| `review` | Re-attempt the questions you most recently got wrong |
| `progress [--explain]` | Dashboard with per-domain readiness; `--explain` shows how it is calculated |
| `history` / `weak-areas` | Past attempts; topics and task statements to study next |
| `bookmarks` | Bookmark lessons, labs and questions |
| `config` | View or change settings (stored in YAML, never credentials) |
| `resources` | Exam guide, AWS documentation, workshops and course docs |
| `datasets` | Generate the synthetic datasets used across labs |
| `claude explain/review/questions` | Optional helpers that use the Claude CLI if it is installed |
| `reset` | Erase all progress |

Use `--help` on any command for its options.

## Curriculum

| Domain | Weight (C02) | Lessons | Modules |
|---|---|---|---|
| D1 Data Preparation for ML and AI | 28% | 10 | Ingesting and storing data · Transforming data and features · Data integrity · Preparing data for GenAI (C02) |
| D2 ML Model and Foundation Model Development | 24% | 10 | Choosing an approach · Training and refining · Analyzing performance · FMs, customization and evaluation (C02) |
| D3 Deployment and Orchestration of ML and AI Workflows | 24% | 10 | Deployment infrastructure · Infrastructure as code · Orchestration and CI/CD · FM, RAG and agent workloads (C02) |
| D4 Operating, Monitoring and Securing ML and AI Solutions | 24% | 8 | Monitoring inference · Infrastructure and cost · Securing ML resources · Operating and securing GenAI (C02) |

Content that only appears on MLA-C02 is marked **(C02)**. Content beyond the exam is marked **[Advanced]**.

## Labs

| ID | Lab | Optional billable step |
|---|---|---|
| D1-L01-LAB | Ingest and store ML data: CSV to partitioned Parquet, streaming buffers, encrypted S3 | yes |
| D1-L03-LAB | Data lake catalog: Glue-style schema inference, partitions and Athena cost | yes |
| D1-L04-LAB | Clean and validate data: profiling, rules, fit/apply cleaning, outliers | no |
| D1-L06-LAB | Feature engineering, selection, leakage, pre-training bias, Feature Store | yes |
| D1-L10-LAB | Prepare data for RAG and fine-tuning: chunking, retrieval evaluation, JSONL validation | no |
| D2-L02-LAB | Frame problems and compare algorithms: baselines, cross-validation, bias/variance | no |
| D2-L04-LAB | SageMaker training jobs: script mode, local runs, model.tar.gz, Spot | yes |
| D2-L05-LAB | Hyperparameter optimization and regularization, AMT configuration | no |
| D2-L07-LAB | Evaluate models: metrics, imbalance, cost-based thresholds, explainability and bias | no |
| D3-L01-LAB | Package a model for SageMaker hosting: handlers, model.tar.gz, container contract | yes |
| D3-L02-LAB | Inference options: real-time, serverless, async, batch, cost and autoscaling | yes |
| D3-L06-LAB | ML pipeline with a quality gate, step caching, registry and experiment log | no |
| D3-L07-LAB | Retraining with Step Functions and EventBridge | no |
| D4-L01-LAB | Data drift and data-quality violations, Model Monitor style | yes |
| D4-L03-LAB | Inference incident with EMF logs, Logs Insights-style queries and alarms | yes |
| D4-L05-LAB | Least privilege for ML roles: lint, evaluate, generate from CloudTrail | no |
| D4-L07-LAB | Secure the ML network: VPC endpoints, isolation, encryption, bucket policies | yes |

Each lab lives in `labs/domain-N/lab-XX-name/` with a `lab.yaml` manifest, a README (objectives, prerequisites, permissions, steps, expected output, troubleshooting, cleanup), `src/` and `validate.py`.

```bash
aws-ml-course lab D1-L01-LAB              # read it
aws-ml-course lab run D1-L01-LAB          # local steps
aws-ml-course lab validate D1-L01-LAB     # checks; records progress
aws-ml-course lab cleanup D1-L01-LAB      # remove local outputs
```

## Capstone projects

The five projects build one fraud-detection platform, and each uses the previous one's output (or rebuilds it).

| ID | Project | Highlights |
|---|---|---|
| P1 | ML data engineering pipeline | Lambda validation, Glue-style ETL to Parquet, catalog and Athena DDL, label quality with five annotators, SageMaker Processing contract |
| P2 | Model development | Baselines, experiment log with data hashes, random search, cost-based threshold, calibration, subgroups, model card, registry |
| P3 | Model deployment | model.tar.gz, contract tests (200/400/415), local `/ping` + `/invocations` load test, choosing an inference option, auto scaling, multi-model endpoint and blue/green rollout simulations |
| P4 | MLOps | Retraining pipeline with champion/challenger gating and failure drills, registry approvals, Step Functions + EventBridge, CI checks, release with a production gate, (C02) prompt regression |
| P5 | Secure ML operations | 21-control posture check, CloudTrail detection, 12 months of monitoring and costed retraining policies, (C02) GenAI guardrails and token spend, a generated risk review |

Each project has a README with a Mermaid architecture diagram, source, optional Terraform or SDK deployment, `validate.py` and cleanup.

## AWS safety model

- **Nothing touches AWS unless you ask.** Steps marked `aws: true` are skipped unless you pass `--aws`.
- **Billable steps need you to type `yes`.** The prompt lists every resource and an approximate cost. Deleting resources needs you to type `delete`.
- **Scripts refuse to run non-interactively.** An AWS script started without a terminal and without confirmation exits with a message instead.
- **No credentials in the course.** It uses your normal AWS credential chain (profile, SSO, environment). Settings never store credentials.
- **Everything is tagged** `Project=mla-academy` and `ManagedBy=aws-ml-course`, and every AWS step has a matching cleanup.
- **Small and short by default.** Endpoints are deleted after their smoke test unless you pass `--keep`. Schedules (Model Monitor, EventBridge) are off or explicit, and the cost of leaving them on is stated.

See [docs/aws-safety.md](docs/aws-safety.md) for the details.

## Assessments and readiness

Questions are tagged by domain, task statement, objective, topic, services, difficulty and type. Types are multiple choice, multiple response, ordering, scenario, architecture and troubleshooting. Options are randomized, answers stay hidden until you submit, and every answer comes with an explanation and a reason why each wrong option is wrong.

The readiness score combines recency-weighted accuracy, the number of questions answered, and lesson and lab coverage per domain, weighted by exam domain. `aws-ml-course progress --explain` shows the formula; [docs/readiness.md](docs/readiness.md) explains it.

## Optional Claude integration

If the [Claude Code](https://docs.claude.com/en/docs/claude-code) CLI is installed, `aws-ml-course claude explain`, `claude review` and `claude questions` send a focused prompt to it. Without it, the prompt is saved as a Markdown file that you can paste into any assistant. The repository also includes [CLAUDE.md](CLAUDE.md) and slash commands in `.claude/commands/` for working on the course with Claude Code. See [docs/claude-integration.md](docs/claude-integration.md).

## Development

```bash
uv sync
uv run pytest -m "not slow"        # fast tests: content integrity, engine, database, CLI end to end
uv run pytest                      # everything, including running labs and projects end to end
uv run python scripts/check_links.py   # check every documentation link (needs internet)
```

Tests use a temporary data directory, so they never touch your progress. Authoring rules are in `docs/authoring/`, the architecture in [docs/architecture.md](docs/architecture.md), and the current state of the build in [BUILD_STATUS.md](BUILD_STATUS.md).

## Repository layout

```
curriculum/          syllabus.yaml and 38 lessons (domain-N/*.md)
labs/                17 labs (domain-N/lab-XX-name/)
projects/            5 capstone projects
assessments/         question bank, domain exam and full exam blueprints
src/aws_ml_course/   the CLI, engines, SQLite persistence, lab toolkit
datasets/            generated synthetic datasets (aws-ml-course datasets)
docs/                architecture, safety, readiness, Claude integration, authoring guides
scripts/             maintenance scripts (link checker)
tests/               pytest suite
```

## License

MIT. See [LICENSE](LICENSE).
