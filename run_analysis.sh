#!/bin/bash
# Run Hermes History Analysis

cd /home/niko/profile/hermeshistory

echo "======================================"
echo "  HERMES HISTORY ANALYSIS"
echo "======================================"
echo ""

# Check if we can run with Hermes LLM
if [ -f "/home/niko/.hermes/hermes-agent/agent/model_router.py" ]; then
    echo "Running with Hermes LLM (full AI summaries)..."
    python3 run_with_hermes_llm.py
else
    echo "Running with heuristic summaries (no LLM)..."
    python3 hermes_history_analyzer.py --max-workers 4
fi

echo ""
echo "======================================"
echo "  Results saved to: /home/niko/profile/hermeshistory/"
echo "======================================"
echo ""
echo "Files created:"
echo "  - session_summaries.json   (all individual session summaries)"
echo "  - global_summary.json      (aggregated data)"
echo "  - global_report.md         (human-readable report)"