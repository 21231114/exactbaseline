import os
import time
import json
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import highspy
import casadi as ca
import matplotlib.pyplot as plt


# ============================================================
# 1. Read MPS file
# ============================================================

def read_mps_with_highspy(mps_path):
    """
    Read an MPS file with HiGHS.

    Extract:
        min or max c^T x
        row_lower <= A x <= row_upper
        col_lower <= x <= col_upper
        integrality information

    Internally, we convert the objective to minimization for IPOPT.
    """
    h = highspy.Highs()
    status = h.readModel(str(mps_path))

    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Failed to read MPS file: {mps_path}, status={status}")

    lp = h.getLp()

    n = lp.num_col_
    m = lp.num_row_

    c_raw = np.array(lp.col_cost_, dtype=float)
    lbx = np.array(lp.col_lower_, dtype=float)
    ubx = np.array(lp.col_upper_, dtype=float)
    lbr = np.array(lp.row_lower_, dtype=float)
    ubr = np.array(lp.row_upper_, dtype=float)

    # Objective sense
    # We use c_min for IPOPT. If original is maximize, minimize -c^T x.
    obj_sense = "min"
    try:
        sense_str = str(lp.sense_).lower()
        if "max" in sense_str:
            obj_sense = "max"
    except Exception:
        obj_sense = "min"

    if obj_sense == "max":
        c_min = -c_raw
    else:
        c_min = c_raw.copy()

    # Sparse matrix A, usually stored column-wise in HiGHS.
    starts = np.array(lp.a_matrix_.start_, dtype=int)
    indices = np.array(lp.a_matrix_.index_, dtype=int)
    values = np.array(lp.a_matrix_.value_, dtype=float)

    if len(starts) == n:
        starts = np.append(starts, len(indices))

    A = sp.csc_matrix((values, indices, starts), shape=(m, n)).tocsr()

    # Integrality information
    integrality = np.zeros(n, dtype=int)
    if hasattr(lp, "integrality_") and len(lp.integrality_) > 0:
        vals = []
        for v in lp.integrality_:
            s = str(v).lower()
            if "integer" in s or "implicit" in s or "semi" in s:
                vals.append(1)
            else:
                try:
                    vals.append(int(v))
                except Exception:
                    vals.append(0)
        integrality = np.array(vals, dtype=int)

    inf = h.getInfinity()

    lbx = np.where(lbx <= -0.5 * inf, -np.inf, lbx)
    ubx = np.where(ubx >= 0.5 * inf, np.inf, ubx)
    lbr = np.where(lbr <= -0.5 * inf, -np.inf, lbr)
    ubr = np.where(ubr >= 0.5 * inf, np.inf, ubr)

    return {
        "c_raw": c_raw,
        "c_min": c_min,
        "A": A,
        "lbr": lbr,
        "ubr": ubr,
        "lbx": lbx,
        "ubx": ubx,
        "integrality": integrality,
        "obj_sense": obj_sense,
    }


def detect_binary_variables(lbx, ubx, integrality):
    """
    Detect binary variables:
        integer and 0 <= x_i <= 1
    """
    is_integer = integrality != 0
    is_binary_bounds = np.isclose(lbx, 0.0) & np.isclose(ubx, 1.0)
    binary_idx = np.where(is_integer & is_binary_bounds)[0]
    return binary_idx


# ============================================================
# 2. Evaluation utilities
# ============================================================

def round_binary_solution(x_cont, binary_idx):
    """
    Round only binary variables.
    Continuous variables are kept as continuous values.
    """
    x_round = x_cont.copy()
    x_round[binary_idx] = (x_cont[binary_idx] >= 0.5).astype(float)
    return x_round


def evaluate_solution(c_raw, A, lbr, ubr, lbx, ubx, x, obj_sense):
    """
    Evaluate a solution on the original linear constraints and bounds.

    Constraint violation is measured as positive violation amount:
        lower violation: max(l - value, 0)
        upper violation: max(value - u, 0)

    Returns:
        total violation
        average violation
        maximum violation
        feasibility flag
    """
    Ax = A @ x

    row_lower_vio = np.maximum(lbr - Ax, 0.0)
    row_upper_vio = np.maximum(Ax - ubr, 0.0)

    row_lower_vio[~np.isfinite(lbr)] = 0.0
    row_upper_vio[~np.isfinite(ubr)] = 0.0

    col_lower_vio = np.maximum(lbx - x, 0.0)
    col_upper_vio = np.maximum(x - ubx, 0.0)

    col_lower_vio[~np.isfinite(lbx)] = 0.0
    col_upper_vio[~np.isfinite(ubx)] = 0.0

    all_violations = np.concatenate([
        row_lower_vio,
        row_upper_vio,
        col_lower_vio,
        col_upper_vio,
    ])

    # Only count finite constraint sides in the denominator.
    num_finite_constraints = (
        np.isfinite(lbr).sum()
        + np.isfinite(ubr).sum()
        + np.isfinite(lbx).sum()
        + np.isfinite(ubx).sum()
    )

    total_violation = float(np.sum(all_violations))
    avg_violation = float(total_violation / max(num_finite_constraints, 1))
    max_violation = float(np.max(all_violations)) if all_violations.size > 0 else 0.0

    feasible = max_violation <= 1e-6

    obj_raw = float(c_raw @ x)

    return {
        "objective_original_sense": obj_raw,
        "objective_sense": obj_sense,
        "total_constraint_violation": total_violation,
        "average_constraint_violation": avg_violation,
        "max_constraint_violation": max_violation,
        "num_finite_constraint_sides": int(num_finite_constraints),
        "feasible": bool(feasible),
    }


def integrality_violation(x, binary_idx):
    if len(binary_idx) == 0:
        return 0.0
    xb = x[binary_idx]
    return float(np.sum(xb * (1.0 - xb)))


# ============================================================
# 3. IPOPT solve for one epsilon
# ============================================================

def make_initial_point(lbx, ubx, binary_idx):
    """
    Construct a simple initial point.
    Binary variables start from 0.5.
    Continuous variables start from the midpoint of finite bounds,
    or 0 if unbounded.
    """
    n = len(lbx)
    x0 = np.zeros(n)

    for i in range(n):
        if np.isfinite(lbx[i]) and np.isfinite(ubx[i]):
            x0[i] = 0.5 * (lbx[i] + ubx[i])
        elif np.isfinite(lbx[i]) and not np.isfinite(ubx[i]):
            x0[i] = max(lbx[i], 0.0)
        elif not np.isfinite(lbx[i]) and np.isfinite(ubx[i]):
            x0[i] = min(ubx[i], 0.0)
        else:
            x0[i] = 0.0

    x0[binary_idx] = 0.5
    return x0


def solve_one_epsilon_ipopt(c_min, A, lbr, ubr, lbx, ubx, binary_idx, eps, x0, ipopt_opts):
    """
    Solve:
        min c_min^T x
        s.t. lbr <= A x <= ubr
             lbx <= x <= ubx
             x_i(1 - x_i) <= eps, for binary variables

    This is a continuous nonconvex NLP.
    IPOPT returns a local stationary point, not a global optimum.
    """
    n = len(c_min)
    x = ca.MX.sym("x", n)

    obj = ca.dot(c_min, x)

    g_list = []
    lbg = []
    ubg = []

    A_csr = A.tocsr()

    # Linear constraints
    for r in range(A_csr.shape[0]):
        start, end = A_csr.indptr[r], A_csr.indptr[r + 1]
        cols = A_csr.indices[start:end]
        vals = A_csr.data[start:end]

        expr = 0
        for col, val in zip(cols, vals):
            expr += float(val) * x[int(col)]

        g_list.append(expr)
        lbg.append(float(lbr[r]) if np.isfinite(lbr[r]) else -np.inf)
        ubg.append(float(ubr[r]) if np.isfinite(ubr[r]) else np.inf)

    # MPCC relaxation constraints for binary variables
    for i in binary_idx:
        i = int(i)
        g_list.append(x[i] * (1.0 - x[i]))
        lbg.append(-np.inf)
        ubg.append(float(eps))

    g = ca.vertcat(*g_list) if len(g_list) > 0 else ca.MX()

    nlp = {
        "x": x,
        "f": obj,
        "g": g,
    }

    opts = {
        "ipopt": ipopt_opts,
        "print_time": False,
    }

    solver = ca.nlpsol("solver", "ipopt", nlp, opts)

    sol = solver(
        x0=x0,
        lbx=lbx,
        ubx=ubx,
        lbg=np.array(lbg, dtype=float),
        ubg=np.array(ubg, dtype=float),
    )

    x_sol = np.array(sol["x"]).reshape(-1).astype(float)
    f_sol = float(sol["f"])
    stats = solver.stats()

    return x_sol, f_sol, stats


# ============================================================
# 4. Run one instance
# ============================================================

def run_instance(mps_path, results_dir, eps_list, ipopt_opts):
    instance_name = Path(mps_path).stem

    model = read_mps_with_highspy(mps_path)

    c_raw = model["c_raw"]
    c_min = model["c_min"]
    A = model["A"]
    lbr = model["lbr"]
    ubr = model["ubr"]
    lbx = model["lbx"]
    ubx = model["ubx"]
    integrality = model["integrality"]
    obj_sense = model["obj_sense"]

    binary_idx = detect_binary_variables(lbx, ubx, integrality)

    if len(binary_idx) == 0:
        raise RuntimeError(
            f"No binary variables detected in {mps_path}. "
            f"The y_i(1-y_i) MPCC relaxation directly applies to binary variables."
        )

    x = make_initial_point(lbx, ubx, binary_idx)

    history = []
    feasible_curve = []

    best_feasible_obj = None
    best_feasible_time = None
    best_feasible_x = None

    total_start = time.time()
    cumulative_time = 0.0

    for eps in eps_list:
        stage_start = time.time()

        try:
            x_sol, f_cont_min, stats = solve_one_epsilon_ipopt(
                c_min=c_min,
                A=A,
                lbr=lbr,
                ubr=ubr,
                lbx=lbx,
                ubx=ubx,
                binary_idx=binary_idx,
                eps=eps,
                x0=x,
                ipopt_opts=ipopt_opts,
            )

            stage_time = time.time() - stage_start
            cumulative_time = time.time() - total_start

            # Warm start next stage
            x = x_sol

            x_round = round_binary_solution(x_sol, binary_idx)

            eval_cont = evaluate_solution(
                c_raw=c_raw,
                A=A,
                lbr=lbr,
                ubr=ubr,
                lbx=lbx,
                ubx=ubx,
                x=x_sol,
                obj_sense=obj_sense,
            )

            eval_round = evaluate_solution(
                c_raw=c_raw,
                A=A,
                lbr=lbr,
                ubr=ubr,
                lbx=lbx,
                ubx=ubx,
                x=x_round,
                obj_sense=obj_sense,
            )

            int_vio = integrality_violation(x_sol, binary_idx)

            return_status = stats.get("return_status", "")
            iter_count = stats.get("iter_count", None)

            # If rounded solution is feasible for original constraints,
            # record best feasible objective over time.
            if eval_round["feasible"]:
                obj_val = eval_round["objective_original_sense"]

                if best_feasible_obj is None:
                    best_feasible_obj = obj_val
                    best_feasible_time = cumulative_time
                    best_feasible_x = x_round.copy()
                else:
                    if obj_sense == "min":
                        improved = obj_val < best_feasible_obj
                    else:
                        improved = obj_val > best_feasible_obj

                    if improved:
                        best_feasible_obj = obj_val
                        best_feasible_time = cumulative_time
                        best_feasible_x = x_round.copy()

                feasible_curve.append({
                    "time": cumulative_time,
                    "best_feasible_objective": float(best_feasible_obj),
                })

            history.append({
                "eps": float(eps),
                "stage_time": float(stage_time),
                "cumulative_time": float(cumulative_time),
                "ipopt_return_status": str(return_status),
                "ipopt_iter_count": int(iter_count) if iter_count is not None else None,
                "continuous_minimization_objective": float(f_cont_min),
                "continuous_original_objective": eval_cont["objective_original_sense"],
                "continuous_integrality_violation": float(int_vio),
                "continuous_total_constraint_violation": eval_cont["total_constraint_violation"],
                "continuous_average_constraint_violation": eval_cont["average_constraint_violation"],
                "continuous_max_constraint_violation": eval_cont["max_constraint_violation"],
                "rounded_original_objective": eval_round["objective_original_sense"],
                "rounded_total_constraint_violation": eval_round["total_constraint_violation"],
                "rounded_average_constraint_violation": eval_round["average_constraint_violation"],
                "rounded_max_constraint_violation": eval_round["max_constraint_violation"],
                "rounded_feasible": eval_round["feasible"],
            })

        except Exception as e:
            stage_time = time.time() - stage_start
            cumulative_time = time.time() - total_start

            history.append({
                "eps": float(eps),
                "stage_time": float(stage_time),
                "cumulative_time": float(cumulative_time),
                "error": repr(e),
            })

            # Stop this instance if IPOPT/CasADi fails at one epsilon.
            break

    total_time = time.time() - total_start

    final_cont = x
    final_round = round_binary_solution(final_cont, binary_idx)

    final_cont_eval = evaluate_solution(
        c_raw=c_raw,
        A=A,
        lbr=lbr,
        ubr=ubr,
        lbx=lbx,
        ubx=ubx,
        x=final_cont,
        obj_sense=obj_sense,
    )

    final_round_eval = evaluate_solution(
        c_raw=c_raw,
        A=A,
        lbr=lbr,
        ubr=ubr,
        lbx=lbx,
        ubx=ubx,
        x=final_round,
        obj_sense=obj_sense,
    )

    result = {
        "instance": instance_name,
        "mps_path": str(mps_path),
        "method": "MPCC-Relax-IPOPT",
        "objective_sense": obj_sense,
        "num_variables": int(len(c_raw)),
        "num_constraints": int(A.shape[0]),
        "num_binary_variables": int(len(binary_idx)),
        "eps_schedule": [float(e) for e in eps_list],
        "ipopt_options": ipopt_opts,
        "history": history,
        "feasible_curve": feasible_curve,
        "final_continuous_eval": final_cont_eval,
        "final_rounded_eval": final_round_eval,
        "best_feasible_objective": None if best_feasible_obj is None else float(best_feasible_obj),
        "best_feasible_time": None if best_feasible_time is None else float(best_feasible_time),
        "found_feasible_solution": best_feasible_obj is not None,
        "total_runtime": float(total_time),
    }

    # Save JSON
    json_path = Path(results_dir) / f"{instance_name}_mpcc_relax_ipopt.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    # Save best feasible solution if found
    if best_feasible_x is not None:
        sol_path = Path(results_dir) / f"{instance_name}_best_feasible_solution.npy"
        np.save(sol_path, best_feasible_x)

    # Plot feasible objective curve if feasible solution was found
    if len(feasible_curve) > 0:
        plot_path = Path(results_dir) / f"{instance_name}_feasible_objective_curve.png"

        times = [p["time"] for p in feasible_curve]
        objs = [p["best_feasible_objective"] for p in feasible_curve]

        plt.figure()
        plt.plot(times, objs, marker="o")
        plt.xlabel("Runtime (seconds)")
        plt.ylabel("Best feasible objective")
        plt.title(f"{instance_name}: feasible objective vs runtime")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close()

        result["feasible_curve_plot"] = str(plot_path)

        # Update JSON with plot path
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)

    return result


# ============================================================
# 5. Batch runner
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances_dir", type=str, default="instances")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument(
        "--eps",
        type=float,
        nargs="+",
        default=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
    )
    args = parser.parse_args()

    instances_dir = Path(args.instances_dir)
    results_dir = Path(args.results_dir)

    results_dir.mkdir(parents=True, exist_ok=True)

    mps_files = sorted(list(instances_dir.glob("*.mps")))

    if len(mps_files) == 0:
        raise RuntimeError(f"No .mps files found in {instances_dir}")

    ipopt_opts = {
        "tol": 1e-6,
        "constr_viol_tol": 1e-6,
        "max_iter": 5000,
        "mu_strategy": "adaptive",
        "hessian_approximation": "limited-memory",
        "print_level": 0,
    }

    summary = []

    for mps_path in mps_files:
        print(f"\n===== Running instance: {mps_path.name} =====")

        try:
            result = run_instance(
                mps_path=mps_path,
                results_dir=results_dir,
                eps_list=args.eps,
                ipopt_opts=ipopt_opts,
            )

            summary.append({
                "instance": result["instance"],
                "status": "finished",
                "found_feasible_solution": result["found_feasible_solution"],
                "best_feasible_objective": result["best_feasible_objective"],
                "final_rounded_total_constraint_violation": result["final_rounded_eval"]["total_constraint_violation"],
                "final_rounded_average_constraint_violation": result["final_rounded_eval"]["average_constraint_violation"],
                "final_rounded_max_constraint_violation": result["final_rounded_eval"]["max_constraint_violation"],
                "total_runtime": result["total_runtime"],
            })

            print(
                f"Finished {mps_path.name}: "
                f"found_feasible={result['found_feasible_solution']}, "
                f"best_obj={result['best_feasible_objective']}, "
                f"runtime={result['total_runtime']:.2f}s"
            )

        except Exception as e:
            summary.append({
                "instance": mps_path.stem,
                "status": "failed",
                "error": repr(e),
            })
            print(f"Failed {mps_path.name}: {repr(e)}")
        
    summary_path = results_dir / "summary_mpcc_relax_ipopt.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBatch finished. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()