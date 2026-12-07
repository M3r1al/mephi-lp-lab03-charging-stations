"""ЛР 3. Размещение зарядных станций с бюджетом и полным покрытием зон."""
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from common import (MIP_OPTIONS, SEED, TOL, ensure, launch, optimal, pyplot, save_csv, save_json)
from report import write_reports


def instance(n, m):
    # Один и тот же вариант при любом запуске. Масштабные задачи имеют отдельные подпотоки.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, n, m]))
    sites = [{"id":f"P{i+1:02}", "xy_km":rng.uniform(0,10,2).round(2).tolist(),
              "cost_million":int(rng.integers(6,13))} for i in range(n)]
    zones = [{"id":f"Z{j+1:02}", "xy_km":rng.uniform(0,10,2).round(2).tolist(),
              "sessions_day":int(rng.integers(15,61))} for j in range(m)]
    return {"seed":SEED, "sites":sites, "zones":zones, "radius_km":5.2,
            "budgets_million":{"Базовый":round(n*3.1), "Дефицитный":round(n*2.5),
                               "Стрессовый":round(n*1.95)}}


def generate():
    data = instance(15,10)
    data["budgets_million"] = {"Базовый": 44, "Дефицитный": 35, "Стрессовый": 29}
    data["branching_case"] = {"sites": 60, "zones": 110, "budget": 62}
    data["scales"] = [[10,7],[20,14],[40,28]]
    return data


def geometry(data):
    sites = data["sites"]
    zones = data["zones"]
    cost = np.array([s["cost_million"] for s in sites])
    demand = np.array([z["sessions_day"] for z in zones])
    sxy = np.array([s["xy_km"] for s in sites])
    zxy = np.array([z["xy_km"] for z in zones])
    dist = np.linalg.norm(sxy[:,None,:]-zxy[None,:,:], axis=2)
    return cost, demand, dist


def build(data, budget, formulation):
    cost,demand,dist = geometry(data)
    n,m = dist.shape
    pairs = np.argwhere(dist <= data["radius_km"])
    strong = formulation == "По каждой зоне"
    groups = len(pairs) if strong else n
    matrix = lil_matrix((m+1+groups,n+len(pairs)), dtype=float)
    lb = np.full(matrix.shape[0], -np.inf)
    ub = np.zeros(matrix.shape[0])
    lb[:m] = ub[:m] = 1
    matrix[m,:n] = cost
    ub[m] = budget
    if not strong:
        factor = 1000 if formulation == "Завышенный M" else 1
        for i,k in enumerate(np.bincount(pairs[:,0], minlength=n)):
            matrix[m+1+i,i] = -factor*k
    objective = np.zeros(matrix.shape[1])
    for h,(i,j) in enumerate(pairs):
        col = n+h
        matrix[j,col] = 1
        row = m+1+(h if strong else i)
        matrix[row,col] = 1
        if strong:
            matrix[row,i] = -1
        objective[col] = demand[j]*dist[i,j]
    return (objective, Bounds(np.zeros(len(objective)),np.ones(len(objective))),
            LinearConstraint(matrix.tocsr(),lb,ub), pairs, n)


def solve(model, relax=False, display=True):
    objective,bounds,constraint,pairs,n = model
    integrality = np.zeros(len(objective),dtype=int)
    if not relax:
        integrality[:n] = 1
    start = perf_counter()
    res = optimal(milp(objective, integrality=integrality, bounds=bounds, constraints=constraint,
                       options={**MIP_OPTIONS,"disp":display}))
    return res, 1000*(perf_counter()-start)


def split(data, model, vector):
    n = len(data["sites"])
    flows = np.zeros((n,len(data["zones"])))
    ii,jj = model[3].T
    flows[ii,jj] = vector[n:]
    return vector[:n],flows


def verify(data, budget, y, x, claimed, *, integer, formulation):
    # Исходные координаты, заявки и смета. Матрица LinearConstraint не используется.
    cost = np.array([s["cost_million"] for s in data["sites"]])
    demand = np.array([z["sessions_day"] for z in data["zones"]])
    site_xy = np.array([s["xy_km"] for s in data["sites"]])
    zone_xy = np.array([z["xy_km"] for z in data["zones"]])
    dx = site_xy[:, 0, None] - zone_xy[:, 0]
    dy = site_xy[:, 1, None] - zone_xy[:, 1]
    dist = np.hypot(dx, dy)
    cover = dist <= data["radius_km"]
    count = cover.sum(axis=1)
    factor = 1000 if formulation == "Завышенный M" else 1
    calculated = float(np.sum(x*dist*demand))
    spent = float(cost@y)
    errors = {"budget_excess":max(0.,spent-budget),
              "zone_balance":float(max(abs(x.sum(axis=0)-1))),
              "forbidden_assignment":float(np.max(np.abs(x[~cover]),initial=0)),
              "box_violation":float(max(0.,-x.min(),x.max()-1,-y.min(),y.max()-1)),
              "big_m_violation":float(max(0.,max(x.sum(axis=1)-factor*count*y))),
              "objective_error":abs(calculated-claimed)}
    if integer or formulation == "По каждой зоне":
        errors["individual_link_violation"] = float(max(0.,np.max(x-y[:,None])))
    if integer:
        errors["integrality"] = float(max(abs(y-y.round())))
    ensure(max(errors.values())<=TOL,f"Ошибка независимой проверки: {errors}")
    return {"spent_million":spent,"session_km_day":calculated,"errors":errors}


def greedy(data,budget):
    cost,demand,dist = geometry(data)
    mask = dist <= data["radius_km"]
    # Сначала закрываем непокрытые зоны по числу сеансов на миллион рублей.
    # Затем добавляем площадку с наибольшим снижением пробега на миллион.
    chosen = []
    remaining = budget
    best = np.full(len(demand),np.inf)
    while True:
        candidates = []
        for i,price in enumerate(cost):
            if i in chosen or price>remaining:
                continue
            gain_cover = int(demand[mask[i] & ~np.isfinite(best)].sum())
            served = mask[i] & np.isfinite(best)
            gain_dist = float(np.dot(np.maximum(best[served]-dist[i,served],0),demand[served]))
            if gain_cover or gain_dist > TOL:
                candidates.append((gain_cover/price, gain_dist/price, -i))
        if not candidates:
            break
        idx = -max(candidates)[2]
        chosen.append(idx)
        remaining -= cost[idx]
        best = np.minimum(best,np.where(mask[idx],dist[idx],np.inf))
    if not np.all(np.isfinite(best)):
        return None
    y = np.zeros(len(cost))
    y[chosen] = 1
    x = np.zeros_like(dist)
    nearest = np.argmin(np.where(mask & (y[:,None]>.5),dist,np.inf),axis=0)
    x[nearest,np.arange(len(demand))] = 1
    return y,x,float(np.dot(best,demand))


def timed_solve(built, relax, label):
    print(label, "LP" if relax else "MILP", "(журнал контрольного запуска)", flush=True)
    res, _ = solve(built,relax)
    times = [solve(built,relax,False)[1] for _ in range(3)]
    return res, float(np.median(times))


def evaluate(data, budget, form, tag):
    built = build(data,budget,form)
    lp,tlp = timed_solve(built,True,tag+" / "+form)
    mip,tmip = timed_solve(built,False,tag+" / "+form)
    vectors = [split(data,built,r.x) for r in (lp,mip)]
    checks = [verify(data,budget,*v,r.fun,integer=integer,formulation=form)
              for v,r,integer in zip(vectors,(lp,mip),(False,True))]
    gap = 100*(mip.fun-lp.fun)/mip.fun
    record = dict(case=tag,formulation=form,sites=len(data["sites"]),zones=len(data["zones"]),
                  rows=built[2].A.shape[0],columns=len(lp.x),budget=budget,
                  lp=lp.fun,milp=mip.fun,lp_gap_pct=gap,lp_ms=tlp,milp_ms=tmip,
                  nodes=int(mip.mip_node_count),mip_gap_pct=100*mip.mip_gap,
                  best_bound=mip.mip_dual_bound,status="optimal")
    return record,vectors,checks


def branching_experiment(config):
    data = instance(config["sites"], config["zones"])
    budget = config["budget"]
    rows, checks = [], {}
    for form in ("По каждой зоне", "Суммарная связка"):
        full, _, verified = evaluate(data, budget, form, "Сравнение деревьев")
        checks[form] = {"LP": verified[0], "MILP": verified[1]}
        built = build(data, budget, form)
        objective, bounds, constraint, pairs, n = built
        integers = np.r_[np.ones(n), np.zeros(len(pairs))]
        root_times = []
        print("Ограничение одним узлом /", form, flush=True)
        for rep in range(4):
            start = perf_counter()
            root = milp(objective, integrality=integers, bounds=bounds, constraints=constraint,
                        options={**MIP_OPTIONS, "node_limit": 1, "disp": rep == 0})
            elapsed = 1000 * (perf_counter() - start)
            # В этой версии SciPy нативный HiGHS status 16 отображается кодом 4.
            expected_stop = "limit" in root.message.lower() and root.mip_node_count == 1
            ensure(root.success or expected_stop, root.message)
            if rep:
                root_times.append(elapsed)
        root_time = float(np.median(root_times))
        if root.x is not None:
            y, x = split(data, built, root.x)
            checks[form]["Корневой план"] = verify(data, budget, y, x, root.fun,
                                                   integer=True, formulation=form)
        rows.append({**full, "root_status": "optimal" if root.success else "node_limit",
                     "root_gap_pct": 100 * root.mip_gap, "root_ms": root_time,
                     "extra_tree_ms": full["milp_ms"] - root_time})
    ensure(abs(rows[0]["milp"] - rows[1]["milp"]) <= TOL, "Оптимумы не совпали")
    return rows, checks


def site_list(data,y):
    return ", ".join(s["id"] for s,open_ in zip(data["sites"],y) if open_>.5)


def experiments(data,out):
    base = data["budgets_million"]["Базовый"]
    strong = "По каждой зоне"
    comps,scenarios,site_rows,assign_rows,heuristics = [],[],[],[],[]
    checks = {}
    bases = {}
    for case,budget in data["budgets_million"].items():
        r,vecs,ck = evaluate(data,budget,strong,case)
        if case=="Базовый":
            comps.append(r)
            bases[strong]=vecs
        checks[case]={"LP":ck[0],"MILP":ck[1]}
        for label,(y,x) in zip(("LP","MILP"),vecs):
            for i,s in enumerate(data["sites"]):
                site_rows.append(dict(scenario=case,model=label,site=s["id"],open_share=y[i],
                                      cost_million=s["cost_million"]))
                for j,z in enumerate(data["zones"]):
                    if x[i,j]>TOL:
                        assign_rows.append(dict(scenario=case,model=label,site=s["id"],zone=z["id"],
                                                share=x[i,j],sessions_day=x[i,j]*z["sessions_day"]))
        y,x=vecs[1]
        scenarios.append({**r,"selected":site_list(data,y),"spent":ck[1]["spent_million"]})
        times=[]
        for _ in range(3):
            start=perf_counter()
            g=greedy(data,budget)
            times.append(1000*(perf_counter()-start))
        g_cost=g_gap=None
        if g is not None:
            gy,gx,g_cost=g
            checks[case]["Жадный"]=verify(data,budget,gy,gx,g_cost,integer=True,formulation=strong)
            g_gap=100*(g_cost-r["milp"])/r["milp"]
        heuristics.append(dict(scenario=case,status="feasible" if g is not None else "infeasible",
                               selected=site_list(data,g[0]) if g is not None else "",
                               greedy_cost=g_cost,greedy_ms=float(np.median(times)),
                               milp_cost=r["milp"],milp_ms=r["milp_ms"],gap_pct=g_gap))
    for form in ("Суммарная связка","Завышенный M"):
        r,vecs,ck=evaluate(data,base,form,"Базовый")
        ensure(abs(r["milp"]-comps[0]["milp"])<=TOL,"Формулировки дали разные целые оптимумы")
        comps.append(r)
        bases[form]=vecs
        checks[form]={"LP":ck[0],"MILP":ck[1]}
    scales=[]
    for n,m in data["scales"]:
        sample=instance(n,m)
        r,_,ck=evaluate(sample,sample["budgets_million"]["Базовый"],strong,f"{n} площадок")
        scales.append(r)
        checks[r["case"]]={"LP":ck[0],"MILP":ck[1]}
    tree_rows, tree_checks = branching_experiment(data["branching_case"])
    for key, values in tree_checks.items():
        checks["Дерево / " + key] = values
    save_csv(out / "branching.csv", tree_rows)
    save_csv(out/"solution.csv",site_rows)
    save_csv(out/"assignments.csv",assign_rows)
    save_csv(out/"scenarios.csv",scenarios)
    save_csv(out/"greedy.csv",heuristics)
    save_csv(out/"formulations.csv",comps)
    save_csv(out/"scaling.csv",scales)
    save_json(out/"check.json",checks)
    draw(data,out,scales,bases[strong][1])
    write_reports(data,out,scenarios,heuristics,comps,scales,bases,checks,tree_rows)


def draw(data,out,scales,plan):
    plt=pyplot()
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    ns=[r["sites"] for r in scales]
    axes[0].plot(ns,[r["milp_ms"] for r in scales],"o-",color="#226687")
    axes[0].set_ylabel("Медиана решения MILP, мс")
    for col,name,color in [("lp_gap_pct","Зазор LP-релаксации","#ab4c30"),
                           ("mip_gap_pct","Итоговый зазор ветвления","#27725c")]:
        axes[1].plot(ns,[r[col] for r in scales],"o-",label=name,color=color)
    axes[1].set_ylabel("Зазор, %")
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.set_xticks(ns)
        ax.set_xlabel("Площадки-кандидаты")
        ax.grid(alpha=.22)
    fig.savefig(out/"scaling.png")
    plt.close(fig)
    y,x=plan
    fig,ax=plt.subplots(figsize=(6.3,5.4),layout="constrained")
    for i,j in zip(*np.where(x>TOL)):
        a,b=data["sites"][i]["xy_km"],data["zones"][j]["xy_km"]
        ax.plot([a[0],b[0]],[a[1],b[1]],color="#91a9b5",linewidth=1,zorder=1)
    for selected,marker,color,label in [(False,"x","#8c959b","Доступная площадка"),
                                       (True,"s","#176281","Открытая станция")]:
        points=[s for i,s in enumerate(data["sites"]) if (y[i]>.5)==selected]
        if points:
            xy=np.array([p["xy_km"] for p in points])
            ax.scatter(*xy.T,marker=marker,color=color,label=label,zorder=3)
            for p in points:
                if selected:
                    right_edge = p["xy_km"][0] > 9
                    ax.annotate(p["id"], p["xy_km"], xytext=(-5 if right_edge else 4, 5),
                                ha="right" if right_edge else "left",
                                textcoords="offset points", fontsize=8)
    xy=np.array([z["xy_km"] for z in data["zones"]])
    ax.scatter(*xy.T,marker="o",color="#ba542f",label="Зона спроса",zorder=2)
    ax.set(xlabel="Координата X, км",ylabel="Координата Y, км",aspect="equal",
           title="Назначения зон в базовом плане")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,fontsize=8,frameon=False)
    fig.savefig(out/"stations.png")
    plt.close(fig)


if __name__=="__main__":
    launch(__file__,generate,experiments)
