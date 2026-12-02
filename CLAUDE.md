# Student Performance Advisor — Project Instructions

## 1. Project Overview

Build a university Agentic AI project called Student Performance Advisor.

The application helps students understand and improve their academic performance using three independent tools orchestrated by LangGraph.

The original university assignment requirements are the primary source of truth.

## 2. Mandatory Technology Stack

- Python 3.11
- LangGraph — Agent orchestration
- LangChain — LLM and tool integration
- Scikit-learn — Regression model
- Pandas — Data processing
- ChromaDB — Vector database
- Neo4j — Graph database
- Sentence Transformers — Embeddings
- Streamlit — User interface
- Pytest — Testing
- Docker Compose — Local infrastructure

Avoid introducing additional frameworks unless genuinely necessary.

## 3. Mandatory Tools

### A. ML Regression Tool
- Train a real regression model.
- Predict student final academic performance.
- Use a suitable educational dataset.
- Implement preprocessing and evaluation.
- Save the trained model and preprocessing pipeline.
- Provide an independent prediction function.
- Validate inputs and handle errors.

### B. ChromaDB RAG Tool
- Collect educational documents.
- Implement document loading and chunking.
- Generate embeddings.
- Store embeddings in ChromaDB.
- Implement semantic retrieval.
- Return relevant passages with source metadata.
- Ensure ingestion is repeatable.

### C. Neo4j Knowledge Graph Tool
- Model academic subjects, topics, skills, prerequisites, and learning resources.
- Create meaningful relationships.
- Use actual Cypher queries.
- Implement database seeding.
- Return structured results.
- Handle missing entities and database errors.

All three tools MUST work independently before integration.

## 4. LangGraph Agent Requirements

LangGraph must control the complete agent workflow.

Implement:
- Typed agent state.
- LLM decision node.
- Tool execution node.
- Conditional routing.
- Clarification handling.
- Final response generation.
- Tool result feedback.
- Iteration counter.
- Structured execution logging.

The LLM must dynamically decide which tool to call.

NEVER execute all three tools automatically for every question.

The agent must support:
- Calling one tool.
- Calling multiple tools when necessary.
- Answering without tools when appropriate.
- Asking for missing information.
- Recovering from tool errors.

## 5. Maximum Five Iterations

This is a mandatory assignment requirement.

- Implement a strict maximum of five agent decision iterations.
- Store the counter in LangGraph state.
- Increment it consistently for every decision cycle.
- Prevent additional tool execution after reaching the limit.
- Generate a final grounded answer when the limit is reached.
- Do not implement five fixed tool calls.

## 6. Logging and Grounding

Log every iteration:

- Iteration number.
- Selected action.
- Selected tool.
- Tool input.
- Tool output.
- Execution status.
- Error details.

All final answers must be based on actual tool results.

Never fabricate:
- Predicted grades.
- Retrieved documents.
- Graph relationships.
- Sources.
- Tool execution results.

Clearly distinguish predictions from actual academic results.

## 7. Development Rules

Follow these rules strictly:

1. Work incrementally, one phase at a time.
2. Inspect existing code before modifying it.
3. Do not rewrite working components unnecessarily.
4. Do not create duplicate implementations.
5. Avoid unnecessary abstractions and dependencies.
6. Keep functions modular and reusable.
7. Use type hints where appropriate.
8. Handle exceptions properly.
9. Keep secrets in environment variables.
10. Never hardcode API keys or passwords.
11. Write tests for every independent tool.
12. Run relevant tests after every implementation phase.
13. Never claim something works without testing it.
14. Do not implement features outside the assignment without approval.

## 8. Token and Context Efficiency

- Read only files relevant to the current task.
- Avoid repeatedly inspecting the entire repository.
- Do not generate unnecessary documentation.
- Prefer focused changes over large rewrites.
- Reuse existing utilities and implementations.
- Avoid repeating explanations already documented.
- Report only relevant changes and test results.
- Never regenerate working components without a reason.

## 9. Implementation Workflow

Follow this order:

Phase 0: Requirements analysis and architecture.

Phase 1: Project foundation and environment setup.

Phase 2: ML Regression Tool.

Phase 3: ChromaDB RAG Tool.

Phase 4: Neo4j Knowledge Graph Tool.

Phase 5: LangGraph Agent.

Phase 6: Streamlit Interface and Integration.

Phase 7: Testing, debugging, and final audit.

Do not skip phases.

Do not begin the next phase until the current phase passes its acceptance criteria.

## 10. Git Rules

- Preserve existing changes.
- Never delete user files without permission.
- Never execute destructive Git commands without approval.
- Keep commits focused and meaningful.
- Do not overwrite existing work unnecessarily.

## 11. Final Deliverables

The completed project must include:

1. Complete source code.
2. Independently working ML tool.
3. Independently working ChromaDB tool.
4. Independently working Neo4j tool.
5. Working LangGraph agent.
6. Saved ML model.
7. Persistent vector database.
8. Neo4j setup and seed scripts.
9. Simple working user interface.
10. Unit and integration tests.
11. Test execution logs.
12. Complete README.
13. Architecture diagram.

## 12. Primary Objective

Build a fully functional, understandable, testable Agentic AI application that satisfies every mandatory university requirement.

Prioritize correctness, simplicity, reliability, and the ability of every team member to explain the implementation.

Do not sacrifice actual functionality for visual appearance or unnecessary complexity.
