# Agentic DomiKnows

AI-powered knowledge graph generation system with human-in-the-loop validation. Build DomiKnows graphs using LLM agents with automated review, execution validation, and sensor workflow management.

## Prerequisites

- Python 3.13
- Node.js 16+ and npm
- OpenAI API KEY
  
## Setup & Run

### Backend Setup
0. Add your OpenAI key by creating a file named `.env` in the folder `Agent/LLM/` and set your key by writing the following:
```
OPENAI_API_KEY=<openai key>
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install Python dependencies:
```bash
pip install -r backend-requirements.txt
pip install -r domiknows-requirements.txt
pip install -r agent-requirements.com
```

4. Install Graphviz on your system by following the instructions in [here](https://graphviz.org/).

3. Run the backend server:
```bash
cd server
python main.py
```

The backend API will be available at `http://localhost:8000`

### Frontend Setup

1. Navigate to frontend directory:
```bash
cd frontend/agentic-domiknows
```

2. Install dependencies:
```bash
npm install
npm audit fix
```

3. Run development server:
```bash
npm run dev
```

Or build and run production server:
```bash
npm run build
npm run start
```

The frontend will be available at `http://localhost:49790`

## Project Structure

- `Agent/` - LLM agents for graph generation, review, and sensors
- `server/` - FastAPI backend server
- `frontend/agentic-domiknows/` - Next.js frontend application
- `Examples/` - Sample DomiKnows implementations created for the agents

## Usage

1. Start both backend and frontend servers
2. Open `http://localhost:49790` in your browser
3. Enter a task description to generate a knowledge graph
4. Review AI-generated code and provide feedback
5. Approve to proceed to sensor workflow configuration

## Running the MongoDB in docker
1) Pull the image from dockerhub
```bash
docker pull mongodb/mongodb-community-server:latest
```
2) Run the Image as a Container

```bash
docker run --name mongodb -p 27017:27017 -d mongodb/mongodb-community-server:latest
```

## How to add a new user?

curl -X POST http://localhost:8001/auth/register \
  -H "Content-Type: application/json" \
  -d $'{"username": "name", "password": "password"}'

## 3 Architecture of the AgenticDomiKnowS System

The system is implemented as a web application composed of a TypeScript/React frontend (Next.js) and a Python backend (FastAPI). We describe the key components and the end‑to‑end data flow tailored to AgenticDomiKnowS.

### 3.1 Backend

The backend is a Python service built with FastAPI, exposing several HTTP REST endpoints to orchestrate human‑in‑the‑loop knowledge‑graph construction, sensor code generation/validation, and artifact delivery. Persistence and interaction/event logging are integrated via MongoDB, enabling reproducible studies and auditability.

- Technology stack and services
  - Framework: FastAPI with CORS middleware and an application lifespan that initializes MongoDB connections (`server/mongodb.py`).
  - State/session: Cookie‑based session management (`sid`) with in‑memory TTL storage (`server/session.py`), combined with JWT bearer tokens for identifying users and associating tokens to sessions (`server/auth.py`).
  - Database: MongoDB for users, access tokens, request/response logs, and longitudinal graph state snapshots.
  - LLM workflow: LangGraph driven pipeline instantiated via `Agent/main.py::pre_process_graph`, building a state machine over multiple agent roles (graph synthesis, execution validation, review, human approval, sensor generation, and property/finalization stages).

- Authentication and session flow
  - Endpoints: `/auth/register`, `/auth/login` (returns JWT), `/whoami`, `/logout`, `/reset-session`.
  - Sessions: A lightweight cookie (`sid`) maintains per‑browser continuity; JWTs are persisted in MongoDB and can be revoked.

- Core evaluation endpoints (selection)
  - `GET /initialize-graph?task_description=...`: Initializes a new LangGraph run for the current session, seeds the BuildState (task id/description, RAG examples, attempt counters) and advances the graph to its first pause point. Graph state is logged to MongoDB (`graph_states`).
  - `POST /continue-graph`: Resumes the LangGraph automaton from the current pause based on the diffs sent by the frontend (e.g., human approval flags, review notes, sensor edits). The backend computes changes, resumes the graph accordingly, and returns the updated BuildState. Each step is appended to the graph state log.
  - `GET /graph-image/{task_id}/{attempt}`: Serves the rendered DomiKnows graph image saved under `graph_images/`.
  - `GET /download-notebook/{session_id}`: Serves the generated Jupyter notebook from `notebooks/` that aggregates the final code artifacts for offline inspection or replication.

- Data modeling
  - User documents and hashed credentials are stored in `users`.
  - JWT entries (with issue/expiry/revocation) are stored in `jwt_tokens`.
  - Request/response telemetry (optionally via `MongoLoggingMiddleware`) is stored in `interactions`.
  - Time‑stamped snapshots of the LangGraph BuildState are stored in `graph_states`, capturing the progression of the evaluation and human interventions.

- RAG and examples
  - On startup, the backend seeds the pipeline with retrieval‑augmented examples from `static/` to guide the LLM agents during graph and sensor generation (`load_all_examples_info("static/")`). The selector in `Agent/main.py` routes task descriptions to relevant examples for graph, sensor, and property stages.

Overall, the backend provides a single, cohesive orchestration layer for agentic graph construction while capturing a complete provenance trail (user, session, state transitions) suitable for human‑centric evaluation studies.

### 3.2 Frontend

The frontend is implemented with Next.js (React + TypeScript), HTML5, and CSS, providing an interactive interface for researchers to configure evaluations and for testers to execute human‑in‑the‑loop steps.

- Technology and structure
  - Framework: Next.js app in `frontend/agentic-domiknows/` with componentized UI: `MainApp.tsx`, `ChatInterface`, `HumanReviewInterface`, `SensorsWorkflow`, `GraphVisualization`, and `FinalFeedbackPage`.
  - API access: Centralized endpoint configuration in `src/config/api.ts` with a base path `/api` to support local proxying and deployment rewrites.

- Capabilities
  - Task input and initialization: Collects a free‑form task description and calls `GET /initialize-graph`.
  - Human approval and revision: Surfaces the current BuildState (graph code drafts, review outcomes, execution notes) and captures human approval or feedback fields, then calls `POST /continue-graph`.
  - Sensor workflow: Displays generated sensor code attempts and execution outputs; allows optional human edits that are replayed and validated server‑side.
  - Artifact access: Renders graph images via `GET /graph-image/{task_id}/{attempt}` and exposes notebook download via `GET /download-notebook/{session_id}`.

The UI separates the concerns of evaluation (approving/rejecting agent proposals, amending sensor code) from data management (initialization, downloads), while keeping the interaction model consistent across stages through the BuildState schema.

### 3.3 Data Flow

Figure (conceptual) illustrates the typical flow in AgenticDomiKnowS:

1) Researcher initializes an evaluation
   - The researcher enters a task description in the frontend. The client invokes `GET /initialize-graph`.
   - The backend seeds the BuildState (Task_ID bound to the session `sid`), selects relevant RAG examples, advances the LangGraph until a pause (e.g., awaiting review/human approval), and returns the current BuildState to the client. A snapshot is written to MongoDB (`graph_states`).

2) Graph construction and review loop
   - The LLM "software engineer" agent proposes a graph code draft; an execution agent validates it and records errors; a reviewer agent provides critique. This continues until programmatic approval or max attempts are reached.
   - The frontend presents drafts, execution notes, and review commentary. The human can approve or request another iteration. Human inputs are sent via `POST /continue-graph`, which resumes the automaton from the pause node.

3) Sensor generation and optional human edits
   - Upon human approval of the graph, the pipeline generates sensor code attempts, executes them, and records outputs/errors. The frontend exposes these attempts and allows the human to apply edits. When edits occur, the backend re‑executes the updated code and updates BuildState accordingly.

4) Finalization and artifacts
   - After sensors are settled, a final property/finalization stage composes the consolidated code and notebook. Researchers can download the notebook (`/download-notebook/{session_id}`) and visualize intermediate/final graphs (`/graph-image/{task_id}/{attempt}`).

This architecture and flow provide an auditable, reproducible, and human‑centered evaluation environment for agentic knowledge‑graph construction with continuous human oversight.
