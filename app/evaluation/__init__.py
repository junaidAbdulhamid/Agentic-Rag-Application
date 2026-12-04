"""Offline evaluation framework (Module 3.1).

Separate from request handling: nothing in app/api imports this package.

    datasets / schemas   golden dataset contract + offline validation
    corpus               isolated evaluation DB + corpus indexing
    adapters             vector | hybrid | agentic -> EvaluationOutput
    telemetry            token usage capture (LangChain configure hook)
    retrieval_eval       Precision/Recall/Hit@K, RR/MRR over evidence spans
    answer_eval          deterministic citation checks + judge selection
    judges               structured LLM judges (estimates)
    agent_eval           abstention, task success, retry/citation metrics
    runner               sequential execution, budget, persistence
    reporting            aggregation, paired bootstrap, report files

Entry point: scripts/run_evaluation.py
"""
