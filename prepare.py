from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["code_module", "code_presentation", "id_student"]
MODULES = ["AAA", "BBB", "DDD", "EEE", "FFF"]
TERMS = ["2013J", "2014J"]
DAYS = [f"w{i}" for i in range(1, 7)]

def prepare(path):
    archive = Path(path)
    audit = {"sha256": sha256(archive.read_bytes()).hexdigest()}
    with ZipFile(archive) as z:
        def read(name, cols=None):
            with z.open(name+".csv") as stream:
                return pd.read_csv(stream, usecols=cols, na_values=["?"])
        info = read("studentInfo", KEY+["final_result"])
        regs = read("studentRegistration")
        assess = read("assessments")
        submitted = read("studentAssessment", ["id_student","id_assessment","date_submitted","is_banked"])
        table = info.merge(regs, on=KEY, validate="1:1")
        audit["all_rows"] = len(table)
        table = table[table.code_module.isin(MODULES) & table.code_presentation.isin(TERMS)]
        audit["selected"] = len(table)
        table = table[table.date_registration.le(41) & (table.date_unregistration.isna() | table.date_unregistration.gt(41))]
        audit["active"] = len(table)
        first = assess[(assess.assessment_type=="TMA") & assess.date.between(0,41)]
        first = first.sort_values("date").drop_duplicates(KEY[:2])
        table = table.merge(first[KEY[:2]+["id_assessment"]],on=KEY[:2],how="left",validate="m:1")
        assert table.id_assessment.notna().all()
        table = table.merge(submitted,on=["id_student","id_assessment"],how="left",validate="1:1")
        table = table[table.is_banked.ne(1)].copy()
        audit["without_transfers"] = len(table)
        table["submitted"] = table.date_submitted.le(41).astype(int)
        table = table.sort_values(["code_presentation","code_module","id_student"]).drop_duplicates("id_student")
        assert table.id_student.is_unique
        audit["unique_learners"] = len(table)
        rows = []
        with z.open("studentVle.csv") as data:
            for chunk in pd.read_csv(data, usecols=KEY+["date","sum_click"], chunksize=300000):
                mask = (chunk.code_presentation.isin(TERMS) & chunk.code_module.isin(MODULES)
                        & chunk.date.between(0,41) & chunk.sum_click.gt(0))
                rows.append(chunk.loc[mask,KEY+["date"]].drop_duplicates())
        visits = pd.concat(rows, ignore_index=True).drop_duplicates()
    visits["week"] = "w"+(1+visits.date//7).astype(str)
    days = visits.groupby(KEY+["week"]).size().unstack("week",fill_value=0)
    table = table.join(days,on=KEY,validate="1:1")
    table[DAYS] = table[DAYS].fillna(0).astype(int)
    assert table.final_result.isin(["Fail","Withdrawn","Pass","Distinction"]).all()
    table["risk"] = table.final_result.isin(["Fail","Withdrawn"]).astype(int)
    table = table.rename(columns={"code_module":"module","code_presentation":"term","final_result":"outcome"})
    cols = ["term","module"]+DAYS+["submitted","outcome","risk"]
    out = table[cols].sample(frac=1,random_state=42).reset_index(drop=True)
    (ROOT/"data").mkdir(exist_ok=True)
    out.to_csv(ROOT/"data"/"weeks.csv",index=False,lineterminator="\n")
    (ROOT/"data"/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit)
    print(pd.crosstab(out.term,out.outcome))

if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Использование: python prepare.py путь_к_архиву_OULAD.zip")
    prepare(sys.argv[1])
