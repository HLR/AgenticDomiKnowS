from __future__ import annotations
import asyncio
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Response, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import sys; sys.path.append("../")
import os, copy
from Agent.main import pre_process_graph
from server.model import typed_dict_to_model, BuildStateModel, typed_dict_changes
from server.session import *
from Agent.utils import load_all_examples_info
from langgraph.types import Command
from server.mongodb import MongoLoggingMiddleware, mongodb_lifespan
from server.auth import (
    UserCreate,
    LoginRequest,
    UserPublic,
    Token,
    CurrentUser,
    register_user,
    authenticate_and_create_token,
    revoke_access_token,
    get_current_token,
    get_current_user,
)

app = FastAPI(lifespan=mongodb_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
#app.add_middleware(MongoLoggingMiddleware)

initial_state, graph = pre_process_graph(
        reasoning_effort=["low","medium","medium"],
        #reasoning_effort="minimal",
        task_id="Deploy",
        task_description="Create a Graph",
        graph_examples=load_all_examples_info(os.path.join(os.path.dirname(__file__), "static/")),
        graph_rag_k=5,
        max_graphs_check=3
    )


async def log_graph_state(
    event: str,
    session_id: str,
    username: Optional[str],
    state_payload: dict,
    meta: Optional[dict] = None,
) -> None:
    collection = getattr(app.state, "mongo_graph_collection", None)
    if collection is None:
        return
    doc = {
        "event": event,
        "session_id": session_id,
        "username": username,
        "timestamp": datetime.utcnow(),
        "state": state_payload,
    }
    if meta:
        doc["meta"] = meta
    await asyncio.to_thread(collection.insert_one, doc)


@app.post("/auth/register", response_model=UserPublic, status_code=201)
async def register(user: UserCreate, request: Request):
    if request.client is None or request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(status_code=403, detail="Registration allowed only from localhost")
    return await register_user(request, user)


@app.post("/auth/login", response_model=Token)
async def login(
    credentials: LoginRequest,
    request: Request,
    ctx = Depends(current_session),
):
    token = await authenticate_and_create_token(request, credentials, ctx["sid"])
    sess = ctx["session"]
    sess["user_id"] = credentials.username
    sess.setdefault("data", {})
    return token


@app.get("/whoami")
async def whoami(
    ctx = Depends(current_session),
    user: CurrentUser = Depends(get_current_user),
):
    sess = ctx["session"]
    sess.setdefault("data", {})
    sess["user_id"] = user.username
    return {
        "session_id": ctx["sid"],
        "user": user.model_dump(),
        "data": sess["data"],
    }


@app.post("/logout")
async def logout(
    request: Request,
    response: Response,
    ctx = Depends(current_session),
    token: Optional[str] = Depends(get_current_token),
    user: CurrentUser = Depends(get_current_user),
):
    sid = ctx["sid"]
    if token:
        await revoke_access_token(request, token)
    SESSIONS.pop(sid, None)
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True, "user": user.username}

@app.post("/reset-session")
async def reset_session(
    request: Request,
    response: Response,
    ctx = Depends(current_session),
    token: Optional[str] = Depends(get_current_token),
    user: CurrentUser = Depends(get_current_user),
):
    sess = ctx["session"]
    sess["data"] = {}
    # We keep user_id to stay authenticated in the session
    return {"ok": True, "user": user.username}


@app.get("/initialize-graph")
async def init_graph(
    task_description: str,
    ctx = Depends(current_session),
    user: CurrentUser = Depends(get_current_user),
):
    sess = ctx["session"]
    sess.setdefault("data", {})
    sess.setdefault("user_id", user.username)
    session_id = ctx["sid"]
    task_id = f"{session_id}_{int(datetime.now().timestamp())}"

    new_state = copy.deepcopy(initial_state)
    new_state["Task_definition"] = task_description
    new_state["Task_ID"] = task_id
    config = {"configurable": {"thread_id": "ID: " + task_id}}
    sess["data"]["config"] = config
    await graph.ainvoke(new_state, config=config)
    build_state = typed_dict_to_model(graph.get_state(config=config).values, BuildStateModel)
    await log_graph_state(
        event="init",
        session_id=task_id,
        username=user.username,
        state_payload=build_state.model_dump(),
        meta={"task_description": task_description},
    )
    return build_state


@app.post("/continue-graph")
async def step_graph(
    buildstate: dict,
    ctx = Depends(current_session),
    user: CurrentUser = Depends(get_current_user),
):
    del buildstate["final_code_output"]
    session_store = ctx["session"]
    session_store.setdefault("data", {})
    config = session_store["data"].get("config")
    if config is None:
        raise HTTPException(status_code=400, detail="Graph session not initialized")
    session_store.setdefault("user_id", user.username)

    state = buildstate
    prev_state = graph.get_state(config=config).values
    new_changes = typed_dict_changes(prev_state, state)
    
    print("=" * 80)
    print("📥 CONTINUE-GRAPH ENDPOINT CALLED")
    print(f"📊 Changes detected: {new_changes}")
    print(f"📊 graph_human_approved in incoming state: {state.get('graph_human_approved')}")
    print(f"📊 graph_human_approved in prev_state: {prev_state.get('graph_human_approved')}")
    print("next steps 1: ",graph.get_state(config=config).next)
    print("=" * 80)

    if 'property_human_text' in new_changes:
        await graph.ainvoke(None, config=ctx["session"]["data"]["config"])
        if new_changes:
            await graph.ainvoke(Command(resume=new_changes), config=ctx["session"]["data"]["config"])
    await graph.ainvoke(None, config=ctx["session"]["data"]["config"])
    print("next steps 2: ",graph.get_state(config=config).next)
    if new_changes:
        await graph.ainvoke(Command(resume=new_changes), config=ctx["session"]["data"]["config"])
    print("next steps 3: ", graph.get_state(config=config).next)
    final_state = graph.get_state(config=config).values
    print("=" * 80)
    print("📤 RETURNING STATE TO FRONTEND")
    print(f"📊 graph_human_approved in final state: {final_state.get('graph_human_approved')}")
    print(f"📊 sensor_codes in final state: {len(final_state.get('sensor_codes', []))} items")
    print("=" * 80)
    
    build_state = typed_dict_to_model(graph.get_state(config=config).values, BuildStateModel)
    await log_graph_state(
        event="step",
        session_id=state.get("Task_ID"),
        username=user.username,
        state_payload=build_state.model_dump(),
        meta={"changes": new_changes},
    )
    return build_state

@app.get("/graph-image/{task_id}/{attempt}")
async def get_graph_image(
    task_id: str,
    attempt: int,
    _user: CurrentUser = Depends(get_current_user),
):
    """
    Retrieve the graph visualization image for a specific task and attempt.
    Images are stored in graph_images/{task_id}_{attempt}.png
    """
    print("=" * 80)
    print("GRAPH IMAGE REQUEST")
    print(f"Task ID: {task_id}")
    print(f"attempt: {attempt}")
    
    # Construct the file path
    image_filename = f"{task_id}_{attempt}.png"
    image_path = os.path.join("graph_images", image_filename)
    
    print(f"Looking for image at: {image_path}")
    print(f"Absolute path: {os.path.abspath(image_path)}")
    
    # Always prefer .png.png version (the actual graph visualization)
    image_path_double_ext = f"{image_path}.png"
    if os.path.exists(image_path_double_ext):
        print(f"Using double extension file: {image_path_double_ext}")
        image_path = image_path_double_ext
    
    print(f"Final path to use: {image_path}")
    print(f"File exists: {os.path.exists(image_path)}")
    
    # List all files in graph_images directory for debugging
    if os.path.exists("graph_images"):
        all_images = os.listdir("graph_images")
        print(f"📂 All files in graph_images/: {all_images}")
    else:
        print("graph_images directory does not exist!")
    
    print("=" * 80)
    
    # Check if file exists
    if not os.path.exists(image_path):
        raise HTTPException(
            status_code=404, 
            detail=f"Graph image not found for task {task_id} at attempt {attempt}. Looking for: {image_path}"
        )
    
    # Return the image file
    return FileResponse(
        image_path,
        media_type="image/png",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )

@app.get("/download-notebook/{session_id}")
async def download_notebook(
    session_id: str,
    _user: CurrentUser = Depends(get_current_user),
):
    """
    Download the generated Jupyter notebook for a specific session.
    Notebooks are stored in notebooks/{session_id}.ipynb
    """
    print("=" * 80)
    print("📓 NOTEBOOK DOWNLOAD REQUEST")
    print(f"📊 Session ID: {session_id}")
    
    # Construct the file path
    notebook_filename = f"{session_id}.ipynb"
    notebook_path = os.path.join("notebooks", notebook_filename)
    
    print(f"📂 Looking for notebook at: {notebook_path}")
    print(f"📂 Absolute path: {os.path.abspath(notebook_path)}")
    print(f"📂 File exists: {os.path.exists(notebook_path)}")
    
    # List all files in notebooks directory for debugging
    if os.path.exists("notebooks"):
        all_notebooks = os.listdir("notebooks")
        print(f"📂 All files in notebooks/: {all_notebooks}")
    else:
        print("⚠️ notebooks directory does not exist!")
    
    print("=" * 80)
    
    # Check if file exists
    if not os.path.exists(notebook_path):
        raise HTTPException(
            status_code=404, 
            detail=f"Notebook not found for session {session_id}. Looking for: {notebook_path}"
        )
    
    # Return the notebook file
    return FileResponse(
        notebook_path,
        media_type="application/x-ipynb+json",
        filename=notebook_filename,
        headers={
            "Content-Disposition": f"attachment; filename={notebook_filename}",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )

if __name__ == "__main__":
    import uvicorn
    import argparse
    parser = argparse.ArgumentParser(description="Run the AgenticDomiKnowS server.")
    parser.add_argument("--port", type=int, default=8001, help="Port to run the server on.")
    args = parser.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)