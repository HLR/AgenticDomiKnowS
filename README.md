# AgenticDomiKnowS (ADS)

[![arXiv](https://img.shields.io/badge/arXiv-2601.00743-b31b1b.svg)](https://arxiv.org/abs/2601.00743)
[![Demo](https://img.shields.io/badge/demo-hlr--demo.egr.msu.edu-blue.svg)](https://hlr-demo.egr.msu.edu/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Code for the paper [An Agentic Framework for Neuro-Symbolic Programming](https://arxiv.org/abs/2601.00743), published in the Proceedings of the 20th Conference on Neurosymbolic Learning and Reasoning (NeSy 2026, PMLR).

AgenticDomiKnowS (ADS) translates free-form natural language task descriptions into complete, executable [DomiKnowS](https://github.com/HLR/DomiKnowS) programs. Neuro-symbolic frameworks such as DomiKnowS integrate symbolic constraints into deep learning models, which can make them more robust, interpretable, and data-efficient, but authoring these programs requires expertise in the library's declarative syntax. ADS removes this barrier with an agentic workflow that generates, executes, and refines each component of the program separately: retrieval-augmented examples ground the generation of the conceptual graph and its logical constraints, while reviewer and execution agents iteratively repair semantic and syntactic errors. An interactive interface supports optional human-in-the-loop refinement of intermediate outputs and exports the final program as a plug-and-play Jupyter notebook.

In our user study, ADS enabled both DomiKnowS experts and non-users to construct complete neuro-symbolic programs in 10 to 15 minutes, whereas manually authoring even a single component of such a program takes about an hour. A hosted instance of the interface is available at [hlr-demo.egr.msu.edu](https://hlr-demo.egr.msu.edu/).

## Prerequisites

- Python 3.13
- Node.js >= 18 and npm >= 9
- Docker (for MongoDB)
- [Graphviz](https://graphviz.org/) installed on the system
- An OpenAI API key

## MongoDB

The backend persists users, JWTs, request logs, and graph-state snapshots in MongoDB. Pull and run the container:

```bash
docker pull mongodb/mongodb-community-server:latest
docker run --name mongodb -p 27017:27017 -d mongodb/mongodb-community-server:latest
```

## Backend Setup

1. Create a `.env` file at the repository root containing your API keys:
   ```
   OPENAI_API_KEY=<your openai key>
   # optional, only needed for offline model experiments
   DEEPSEEK_API_KEY=<your deepseek key>
   MOONSHOT_API_KEY=<your moonshot key>
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the backend server:
   ```bash
   cd server
   python main.py
   ```
   The API will be available at `http://localhost:8001`.

## Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd frontend/agentic-domiknows
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Run the development server:
   ```bash
   npm run dev
   ```

   Or build and run in production mode:
   ```bash
   npm run build
   npm run start
   ```

   The frontend will be available at `http://localhost:49790`.

## Adding a New User

User registration is restricted to localhost. From the server host, run:

```bash
curl -X POST http://localhost:8001/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username": "name", "password": "password"}'
```

## Project Structure

- `Agent/` — LLM agents for graph generation, review, and sensors
- `server/` — FastAPI backend
- `frontend/agentic-domiknows/` — Next.js frontend
- `domiknows/` — DomiKnows library code and example datasets
- `Examples/` — Sample DomiKnows implementations used as RAG seeds

## Usage

1. Start MongoDB, the backend, and the frontend.
2. Open `http://localhost:49790` in your browser.
3. Enter a task description to generate a knowledge graph.
4. Review the AI-generated code and provide feedback.
5. Approve to proceed to the sensor workflow configuration.

## Architecture

The system is a web application composed of a TypeScript/React frontend (Next.js) and a Python backend (FastAPI). The sections below describe each layer and the end-to-end data flow.

### Backend

The backend is a FastAPI service exposing REST endpoints to orchestrate human-in-the-loop knowledge-graph construction, sensor code generation/validation, and artifact delivery. Persistence and interaction logging are integrated via MongoDB, enabling reproducible studies and auditability.

- **Technology stack and services**
  - Framework: FastAPI with CORS middleware and an application lifespan that initializes MongoDB connections (`server/mongodb.py`).
  - State/session: Cookie-based session management (`sid`) with in-memory TTL storage (`server/session.py`), combined with JWT bearer tokens for identifying users and associating tokens to sessions (`server/auth.py`).
  - Database: MongoDB for users, access tokens, request/response logs, and longitudinal graph-state snapshots.
  - LLM workflow: a LangGraph-driven pipeline instantiated via `Agent/main.py::pre_process_graph`, which builds a state machine over multiple agent roles (graph synthesis, execution validation, review, human approval, sensor generation, and property/finalization stages).

- **Authentication and session flow**
  - Endpoints: `/auth/register`, `/auth/login` (returns JWT), `/whoami`, `/logout`, `/reset-session`.
  - Sessions: a lightweight cookie (`sid`) maintains per-browser continuity; JWTs are persisted in MongoDB and can be revoked.

- **Core evaluation endpoints**
  - `GET /initialize-graph?task_description=...` — initializes a new LangGraph run for the current session, seeds the BuildState (task id/description, RAG examples, attempt counters), and advances the graph to its first pause point. Graph state is logged to MongoDB (`graph_states`).
  - `POST /continue-graph` — resumes the LangGraph automaton from the current pause based on diffs sent by the frontend (human approval flags, review notes, sensor edits). Each step is appended to the graph-state log.
  - `GET /graph-image/{task_id}/{attempt}` — serves the rendered DomiKnows graph image from `graph_images/`.
  - `GET /download-notebook/{session_id}` — serves the generated Jupyter notebook from `notebooks/` that aggregates the final code artifacts for offline inspection or replication.

- **Data modeling**
  - User documents and hashed credentials in `users`.
  - JWT entries (issue/expiry/revocation) in `jwt_tokens`.
  - Optional request/response telemetry (via `MongoLoggingMiddleware`) in `interactions`.
  - Time-stamped snapshots of the LangGraph BuildState in `graph_states`, capturing the progression of the evaluation and human interventions.

- **RAG and examples**
  - On startup the backend seeds the pipeline with retrieval-augmented examples from `static/` to guide the LLM agents during graph and sensor generation (`load_all_examples_info("static/")`). The selector in `Agent/main.py` routes task descriptions to relevant examples for the graph, sensor, and property stages.

### Frontend

The frontend is implemented with Next.js (React + TypeScript), providing an interactive interface for researchers to configure evaluations and for testers to execute human-in-the-loop steps.

- **Technology and structure**
  - Next.js app in `frontend/agentic-domiknows/` with a componentized UI: `MainApp.tsx`, `ChatInterface`, `HumanReviewInterface`, `SensorsWorkflow`, `GraphVisualization`, and `FinalFeedbackPage`.
  - Centralized endpoint configuration in `src/config/api.ts` (base path `/api`) supports local proxying and deployment rewrites. All requests go through `src/utils/apiClient.ts`, which attaches the bearer token from `localStorage` and includes cookies for session fallback.

- **Capabilities**
  - Task input and initialization: collects a free-form task description and calls `GET /initialize-graph`.
  - Human approval and revision: surfaces the current BuildState (graph code drafts, review outcomes, execution notes) and captures human approval or feedback, then calls `POST /continue-graph`.
  - Sensor workflow: displays generated sensor code attempts and execution outputs; allows optional human edits that are replayed and validated server-side.
  - Artifact access: renders graph images via `GET /graph-image/{task_id}/{attempt}` and exposes notebook download via `GET /download-notebook/{session_id}`.

### Data Flow

1. **Researcher initializes an evaluation.** The researcher enters a task description in the frontend; the client invokes `GET /initialize-graph`. The backend seeds the BuildState (Task_ID bound to the session `sid`), selects relevant RAG examples, advances the LangGraph until a pause (e.g., awaiting review/human approval), and returns the current BuildState. A snapshot is written to MongoDB (`graph_states`).

2. **Graph construction and review loop.** The LLM software-engineer agent proposes a graph code draft; an execution agent validates it and records errors; a reviewer agent provides critique. This continues until programmatic approval or max attempts are reached. The frontend presents drafts, execution notes, and review commentary; the human can approve or request another iteration. Inputs are sent via `POST /continue-graph`, resuming the automaton.

3. **Sensor generation and optional human edits.** Upon human approval of the graph, the pipeline generates sensor code attempts, executes them, and records outputs/errors. The frontend exposes these attempts and allows human edits; when edits occur the backend re-executes the updated code and updates BuildState.

4. **Finalization and artifacts.** After sensors are settled, a final property/finalization stage composes the consolidated code and notebook. Researchers can download the notebook (`/download-notebook/{session_id}`) and visualize intermediate/final graphs (`/graph-image/{task_id}/{attempt}`).

This architecture provides an auditable, reproducible, and human-centered evaluation environment for agentic knowledge-graph construction with continuous human oversight.
