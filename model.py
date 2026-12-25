from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WEEKS = [f"w{i}" for i in range(1,7)]
FEATURES = WEEKS + ["submitted"]

def read_data():
    df = pd.read_csv(ROOT/"data"/"weeks.csv")
    if df.isna().any().any() or set(df.term)!={"2013J","2014J"}:
        raise ValueError("Неполная таблица наблюдений")
    if not df[WEEKS].isin(range(8)).all().all() or not df.submitted.isin([0,1]).all():
        raise ValueError("Недопустимые значения признаков")
    if not df.risk.eq(df.outcome.isin(["Fail","Withdrawn"]).astype(int)).all():
        raise ValueError("Ошибка разметки")
    return df[df.term=="2013J"].copy(),df[df.term=="2014J"].copy()

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

def fit(train, penalty=1.0, max_iter=60, tol=1e-8):
    x=train[FEATURES].to_numpy(dtype=float)
    y=train.risk.to_numpy(dtype=float)
    avg=x.mean(axis=0)
    std=x.std(axis=0)
    std[std==0]=1.
    z=np.column_stack([np.ones(len(x)),(x-avg)/std])
    reg=np.diag([0.]+[penalty]*x.shape[1])
    beta=np.zeros(z.shape[1])
    for step in range(1,max_iter+1):
        p=sigmoid(z@beta)
        gradient=z.T@(p-y)+reg@beta
        hessian=z.T@((p*(1-p))[:,None]*z)+reg
        update=np.linalg.solve(hessian,gradient)
        beta-=update
        if np.max(np.abs(update))<tol:
            break
    else:
        raise ArithmeticError("Метод Ньютона не сошёлся")
    return dict(features=FEATURES,mean=avg.tolist(),scale=std.tolist(),coef=beta.tolist(),
                penalty=penalty,iterations=step,tolerance=tol,max_iter=max_iter)

def predict(model,x):
    x=np.asarray(x,dtype=float)
    if x.ndim==0 or x.shape[-1]!=len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Нужны шесть недель и отметка о работе")
    if not np.isin(x[...,:6],range(8)).all() or not np.isin(x[...,6],[0,1]).all():
        raise ValueError("За неделю возможно от 0 до 7 активных дней, сдача работы кодируется 0 или 1")
    return sigmoid((x-model["mean"])/model["scale"]@np.array(model["coef"][1:])+model["coef"][0])

def measures(y,flag):
    true=np.asarray(y,dtype=bool)
    flag=np.asarray(flag,dtype=bool)
    tp,fp,fn,tn=(int(v.sum()) for v in (flag&true,flag&~true,~flag&true,~flag&~true))
    return dict(n=len(true),flagged=tp+fp,tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                accuracy=(tp+tn)/len(true),f1=2*tp/max(1,2*tp+fp+fn))

def auc(y,score):
    y=np.asarray(y,dtype=bool)
    pos=int(y.sum())
    ranks=pd.Series(np.asarray(score)).rank(method="average").to_numpy()
    return float((ranks[y].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos)))

def top_k(scores,k):
    result=np.zeros(len(scores),dtype=bool)
    result[np.argsort(-np.asarray(scores,dtype=float),kind="stable")[:k]]=True
    return result

def compare(test,p,threshold=.5):
    y=test.risk.to_numpy()
    simple=test.submitted.eq(0).to_numpy()
    k=int(simple.sum())
    return {"rule":measures(y,simple),"same_limit":measures(y,top_k(p,k)),
            "model":measures(y,p>=threshold),"auc":auc(y,p),
            "baseline_rate":float(y.mean()),"threshold":threshold}

def run():
    train,test=read_data()
    model=fit(train)
    p=predict(model,test[FEATURES])
    report=compare(test,p)
    report.update(train_n=len(train),test_n=len(test))
    result=ROOT/"results"
    result.mkdir(exist_ok=True)
    for name,obj in [("model",model),("metrics",report)]:
        (result/(name+".json")).write_text(json.dumps(obj,indent=2),encoding="utf-8")
    test.assign(probability=p.round(9),prediction=(p>=.5).astype(int)).to_csv(result/"predictions.csv",index=False)
    pd.DataFrame([dict(threshold=i/100,**measures(test.risk,p>=i/100))
                  for i in range(10,95,5)]).to_csv(result/"thresholds.csv",index=False)
    print(json.dumps(report,indent=2))
    print("Итераций:",model["iterations"])

if __name__=="__main__":
    run()
