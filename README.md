# PaperVerse

**An AI-assisted workspace for designing paper models.** PaperVerse takes a short description, images, or video and helps a maker review designs, inspect a 3D model, and prepare printable patterns and assembly instructions.

[中文项目说明](README.zh-CN.md) · [Workspace preview](#try-the-workspace) · [Plan revision example](#see-what-changes-after-an-edit) · [Architecture diagram](agent/docs/architecture/lowpoly-open-agent-blueprint-final.png)

![The apple project in PaperVerse. A 3D workshop and task log sit between the project list and the design conversation.](examples/workshop.png)

*Preview with sample data. The maker wants a simple paper apple for a desk and asks whether the leaf can be easier to assemble. The workshop shows which steps are complete and which are still in progress.*

## Try the workspace

The preview uses the project's local sample data. You can explore the interface without a GPU, an API key, or a running backend. Use Node.js 24.15 and npm 11.12.1.

```sh
git clone https://github.com/BokbokSing/PaperVerse.git
cd PaperVerse/agent/frontend
npm ci
npm start -- --configuration preview
```

Open [localhost:4200](http://localhost:4200/) in a desktop browser with WebGL enabled. The interface is in Chinese.

1. Click **开始** (Start), then select **简单苹果纸模创作** (Paper apple) in the left sidebar.
2. On **创作桌面** (Desk), compare the project notes and design proposals.
3. Open **平板电脑** (Tablet) to see the 3D workshop and task history shown above.

The preview displays simulated progress. It does not run models or generate new fabrication files. The default app uses the product API.

## See what changes after an edit

Suppose the apple’s silhouette needs a better reconstruction. The reference views are still useful, but the geometry and the pattern that depends on it need updating. Run this example from the repository root with Python 3.10 or later. It uses only the standard library and the project code.

```sh
python3 examples/revise_plan.py
```

The example applies a patch to the `shape` node of a sample plan. The compiler checks the base plan hash, records the reason for the change, and computes which downstream jobs need to run again.

```text
Retain: capture
Recompute: shape, segment, abstract_plan, abstract_build, connector, cutplan, unfold, manual, texture, quality, package
```

This example exercises the real [plan revision code](agent/src/lowpoly_agent/plan_patch.py) with synthetic planning reports. It stops before executing the jobs.

## Explore the source

| Question | Starting point |
| --- | --- |
| How does the workspace track a design session? | [Workspace state](agent/frontend/src/app/core/state/workspace.store.ts) and [job-to-UI mapping](agent/frontend/src/app/core/adapters/product-bff/product-bff.mapper.ts) |
| How do agent proposals become executable plans? | [Plan compiler](agent/src/lowpoly_agent/plan_compiler.py) and [papercraft rules](agent/src/lowpoly_agent/lowpoly_plan_plugin.py) |
| How are dependencies and job results managed? | [DAG engine](agentd/dag_engine.py) and [domain jobs](agentd/domain_jobs.py) |
| How does the pipeline handle fabrication? | [Papercraft tools](agent/domain/src/lowpoly_paper) and [workflow diagram](agent/docs/architecture/lowpoly-report-evidence-bound-technical-dag-final.png) |

## Local checks

Run the following commands from the repository root in a POSIX shell. The frontend tests use the dependencies installed during the preview setup.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install pytest
PYTHONPATH=agent/src:agentd python -m pytest -q agent/tests agentd/tests
cd agent/frontend
npm run test:ci
npm run build
```

These checks cover the application backend, execution service, and frontend. Full generation requires separately configured model services and hardware. See [deployment notes in Chinese](README.zh-CN.md), [service definitions](compose.yaml), and [example configuration](.env.example). Use your own credentials locally. Model weights and third-party runtimes are distributed separately under their respective terms.

## Project background

PaperVerse is a team project developed for an NVIDIA hackathon. The initial commit preserves the team’s source snapshot. The English guide, local preview target, runnable plan example, and test path fixes were added for this public edition. The code uses the internal names `LowPoly` for the papercraft pipeline and `agentd` for the execution service.
