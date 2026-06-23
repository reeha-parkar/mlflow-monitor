import mlflow
import pandas as pd

# 1. Connect directly to your active loopback port
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("paper-hybrid-rag-eval")

print("Step 1: Querying server for the latest evaluation run metadata...")
runs = mlflow.search_runs(
    experiment_names=["paper-hybrid-rag-eval"], 
    max_results=1, 
    order_by=["attributes.start_time DESC"]
)

if not runs.empty:
    latest_run_id = runs.iloc[0]["run_id"]
    latest_run_name = runs.iloc[0]["tags.mlflow.runName"]
    print(f"Target Run Found: '{latest_run_name}' (ID: {latest_run_id})")
    print("="*100)
    print("Step 2: Querying trace assessments directly from the backend database...")
    # MLflow 3.x Standard: Pull evaluation data frame rows by Run ID
    traces_df = mlflow.search_traces(run_id=latest_run_id)
    
    if not traces_df.empty:
        print("\n" + "="*75)
        print(f"TERMINAL EVALUATION DATAFRAME FOR: {latest_run_name}")
        print("="*75 + "\n")
        
        # Configure Pandas layout padding for clear VS Code console visualization
        pd.set_option('display.max_columns', None)
        pd.set_option('display.max_colwidth', 35)
        pd.set_option('display.width', 1000)
        
        # Helper to automatically unpack nested assessment structures dynamically
        def flatten_assessments(assessments_list):
            if not isinstance(assessments_list, list):
                return {}
            flat_scores = {}
            for item in assessments_list:
                name = item.get("name") or item.get("title") or "metric"
                # Extract either the raw scalar score or the categorical string status
                val = item.get("score") if item.get("score") is not None else item.get("status")
                if val is not None:
                    flat_scores[name] = val
            return flat_scores

        # Isolate core strings and bind them back to the flattened metric columns
        scores_df = pd.json_normalize(traces_df["assessments"].apply(flatten_assessments))
        final_display_df = pd.concat([traces_df[["inputs", "outputs"]], scores_df], axis=1)
        
        print(final_display_df)
    else:
        print(f"Trace query complete: No rows were recorded for Run ID: {latest_run_id}")
else:
    print("Critical: No runs discovered under the 'paper-hybrid-rag-eval' experiment context.")