import pandas as pd
import pulp

# -------------------------
# 1. READ EXCEL FILES FOR INPUT
# -------------------------

process_file = r"C:\Users\stina\OneDrive\Documents\Master Science of Logistics\VÅR 2026\Data\ProcessOverview.xlsx"
capacity_file = r"C:\Users\stina\OneDrive\Documents\Master Science of Logistics\VÅR 2026\Data\BiweeklyResourceData.xlsx"

process_df = pd.read_excel(process_file, sheet_name="Job with process no ID")
cap_df = pd.read_excel(capacity_file, sheet_name="Ark1")

# -------------------------
# 2. PREPARE DATA
# -------------------------

process_df["job_id"] = process_df["SEQ_NUM"] % 100
process_df["PRED_SEQ"] = pd.to_numeric(process_df["PRED_SEQ"], errors="coerce")
process_df["pred_job_id"] = process_df["PRED_SEQ"] % 100

unique_ops = process_df.drop_duplicates(subset=["SEQ_NUM"]).copy()

cap_df = cap_df.rename(columns={cap_df.columns[0]: "RESOURCE_ID"})
cap_df["RESOURCE_ID"] = pd.to_numeric(cap_df["RESOURCE_ID"], errors="coerce")

# -------------------------
# 3. SETS
# -------------------------

projects = [1, 2, 3, 4, 5, 6]
jobs = sorted(process_df["job_id"].unique().tolist())
resources = sorted(process_df["PROCESS_ID"].unique().tolist())

H = 50
periods = list(range(1, H + 1))

# -------------------------
# 4. PARAMETERS
# -------------------------

release_time = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}
due_date = {1: 11, 2: 11, 3: 18, 4: 18, 5: 24, 6: 24}

predecessors = {}
for j in jobs:
    pred_list = process_df.loc[process_df["job_id"] == j, "pred_job_id"].dropna().tolist()
    predecessors[j] = sorted(set(int(p) for p in pred_list if int(p) != j))

resource_consumption = (
    unique_ops.groupby(["job_id", "PROCESS_ID"])["TOTAL_PROCESS_TIME"]
    .sum()
    .to_dict()
)

processing_time = (
    unique_ops.groupby("job_id")["TOTAL_PROCESS_TIME"]
    .sum()
    .to_dict()
)

availability = {}
for k in resources:
    row = cap_df.loc[cap_df["RESOURCE_ID"] == k]

    if row.empty:
        raise ValueError(f"Resource {k} not found in capacity file")

    for t in periods:
        if t in row.columns:
            val = row.iloc[0][t]
        elif str(t) in row.columns:
            val = row.iloc[0][str(t)]
        else:
            raise ValueError(f"Period column {t} not found in capacity file")

        availability[(k, t)] = float(val)

# -------------------------
# 5. DECISION VARIABLES
# -------------------------

model = pulp.LpProblem("Scheduling_Variant_A", pulp.LpMinimize)

x = pulp.LpVariable.dicts(
    "x",
    ((i, j, t) for i in projects for j in jobs for t in periods),
    cat="Binary"
)

F = pulp.LpVariable.dicts(
    "F",
    projects,
    lowBound=0,
    cat="Continuous"
)

L = pulp.LpVariable.dicts(
    "L",
    projects,
    lowBound=0,
    cat="Continuous"
)

# -------------------------
# 6. OBJECTIVE FUNCTION
# -------------------------

model += pulp.lpSum(L[i] for i in projects), "Minimize_total_tardiness"

# -------------------------
# 7. CONSTRAINTS
# -------------------------

# 1. Each job must start exactly once within the allowed time horizon
for i in projects:
    for j in jobs:
        model += (
            pulp.lpSum(x[(i, j, t)] for t in periods if t >= release_time[i]) == 1
        ), f"Assign_once_proj_{i}_job_{j}"

# 2. A job cannot start before all its predecessor jobs are finished
for i in projects:
    for j in jobs:
        for m in predecessors[j]:
            model += (
                pulp.lpSum(t * x[(i, m, t)] for t in periods)
                <= pulp.lpSum(t * x[(i, j, t)] for t in periods)
            ), f"Precedence_proj_{i}_{m}_before_{j}"

            #Note: a job can be scheduled within the same bucket of its predecessor, but it cannot be in an earlier time bucket than its predecessor

# 3. Total resource consumption cannot exceed total resource availability for its assigned time bucket
for k in resources:
    for t in periods:
        model += (
            pulp.lpSum(
                resource_consumption.get((j, k), 0) * x[(i, j, t)]
                for i in projects
                for j in jobs
            )
            <= availability[(k, t)]
        ), f"Capacity_resource_{k}_period_{t}"

# 4. Project completion time must be greater than or equal to the finish time of every job in said project
for i in projects:
    for j in jobs:
        model += (
            F[i] >= pulp.lpSum(t * x[(i, j, t)] for t in periods)
        ), f"Project_{i}_finish_after_job_{j}"

# 5. Tardiness shall only capture late completion time or zero when completion is on time
for i in projects:
    model += (
        L[i] >= F[i] - due_date[i]
    ), f"Tardiness_definition_project_{i}"

# -------------------------
# 8. SOLVE
# -------------------------

solver = pulp.PULP_CBC_CMD(msg=1, timeLimit=120)
model.solve(solver)

status = pulp.LpStatus[model.status]
print("\nSolver status:", status)

if status not in ["Optimal", "Not Solved", "Undefined", "Integer Feasible"]:
    print("No usable solution found.")
    raise SystemExit

# -------------------------
# 9. PRINT RESULTS
# -------------------------

print("\nObjective value (total tardiness in buckets):", pulp.value(model.objective))

for i in projects:
    actual_finish = max(
        t for j in jobs for t in periods
        if pulp.value(x[(i, j, t)]) is not None and pulp.value(x[(i, j, t)]) > 0.5
    )

    print(f"\nProject {i}:")
    print(f"  Actual completion bucket = {actual_finish}")
    print(f"  Model variable F[{i}] = {pulp.value(F[i]):.2f}")
    print(f"  Tardiness L[{i}] = {pulp.value(L[i]):.2f}")
    print(f"  Due bucket D[{i}] = {due_date[i]}")

print("\nJob assignment summary:")
for i in projects:
    print(f"\nProject {i}:")
    for j in jobs:
        assigned_period = None
        for t in periods:
            val = pulp.value(x[(i, j, t)])
            if val is not None and val > 0.5:
                assigned_period = t
                break

        print(
            f"P{i}-J{j}: "
            f"assigned bucket = {assigned_period}, "
            f"predecessors = {predecessors[j]}, "
            f"processing_time = {processing_time.get(j, 0):.2f}"
        )