import json
import altair as alt
import pandas as pd
import streamlit as st
from model import ROOT, FEATURES, read_data, predict, measures, compare, top_k

st.set_page_config(page_title="Шестая неделя", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{max-width:1180px;padding-top:1.75rem;padding-bottom:2rem}
[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbar"]{display:none}
[data-testid="stMain"]{background:#fcfdfc}
.stApp h1{font-size:2.25rem;font-weight:720;letter-spacing:-.04em;padding:0 0 .1rem}
.stApp h3{font-size:1.22rem;padding:.1rem 0 .25rem;letter-spacing:-.02em}
[data-baseweb="tab-list"]{gap:2.2rem}
[data-baseweb="tab"] p{font-size:1rem;font-weight:600}
[data-testid="stTabs"] [role="tabpanel"]{padding-top:1.3rem}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-weight:620;letter-spacing:-.025em}
.eyebrow{font-size:.76rem;letter-spacing:.13em;color:#0b7069;font-weight:700}
.intro{color:#486075;font-size:1rem;margin-top:-.25rem}
.result{font-size:3.3rem;font-weight:700;letter-spacing:-.04em;line-height:1.1}
[data-testid="stMetricLabel"] p{font-size:.88rem}
</style>""",unsafe_allow_html=True)

def pct(v):
    return f"{v*100:.1f}".replace(".",",")+" %"
def num(v):
    return f"{v:,}".replace(","," ")
def tag(t):
    st.markdown(f'<div class="eyebrow">{t}</div>',unsafe_allow_html=True)
def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value)

@st.cache_data(show_spinner=False)
def load(blob):
    m=json.loads(blob)
    train,test=read_data()
    p=predict(m,test[FEATURES])
    return m,len(train),test,p,compare(test,p)

model,n_train,test,probs,report=load((ROOT/"results/model.json").read_text(encoding="utf-8"))
tag("УЧЕБНАЯ АНАЛИТИКА")
st.title("Шестая неделя")
st.markdown('<div class="intro">Планирование консультаций по активности в электронном курсе</div>',unsafe_allow_html=True)
individual,plan,quality=st.tabs(["Прогноз для студента","План консультаций","Проверка модели"])
with individual:
    left,right=st.columns([1.62,1],gap="large")
    with left:
        st.subheader("Сколько дней студент работал на платформе?")
        st.caption("Активным считается день хотя бы с одним обращением к материалам курса.")
        weeks=[col.number_input(f"Нед. {i}",0,7,v,1,key=f"week{i}") for i,(col,v) in enumerate(
            zip(st.columns(6,gap="small"),[4,4,3,2,1,0]),start=1)]
        submitted=st.toggle("Первая письменная работа сдана к концу шестой недели",value=True)
        frame=pd.DataFrame({"Неделя":[f"{i}-я" for i in range(1,7)],"Дни":weeks})
        base=alt.Chart(frame).encode(x=alt.X("Неделя:N",axis=alt.Axis(title=None,labelAngle=0,labelPadding=9)),
            y=alt.Y("Дни:Q",scale=alt.Scale(domain=[0,7.6]),axis=alt.Axis(values=list(range(8)),title=None)))
        chart=(base.mark_area(color="#cce9e3",opacity=.7)+base.mark_line(color="#08766c",strokeWidth=3,
            point=alt.OverlayMarkDef(size=80,filled=True)).encode(tooltip=["Неделя","Дни"])
            ).properties(height=196).configure_view(stroke=None).configure_axis(domain=False,ticks=False,gridColor="#e0e9e9",labelFontSize=13)
        st.altair_chart(chart,width="stretch",theme=None)
    with right:
        score=float(predict(model,weeks+[int(submitted)]))
        with st.container(border=True):
            tag("РИСК НЕУСПЕШНОГО ИСХОДА")
            color="#a04d17" if score>=.5 else "#08766c"
            st.markdown(f'<div class="result" style="color:{color}">{pct(score)}</div>',unsafe_allow_html=True)
            st.caption("Порог для приглашения на консультацию составляет 50 %.")
            if score>=.5:
                st.subheader("Предложить консультацию")
                st.write("Уточните причину снижения активности и предложите разобрать задание." if submitted and sum(weeks[:3])>sum(weeks[3:]) else
                         "Уточните, что помешало сдать первую работу, и обсудите удобное время встречи." if not submitted else "Обсудите со студентом, нужна ли ему помощь в освоении курса.")
            else:
                st.subheader("Плановое сопровождение")
                st.write("Оставьте студенту возможность записаться на консультацию по собственной инициативе.")
            st.caption("Прогноз не влияет на оценку или допуск к аттестации.")
    st.caption("Прототип на данных Open University (OULAD). Неуспешный исход означает неудовлетворительную оценку или уход с курса после шестой недели.")

with plan:
    st.subheader("Сколько консультаций можно провести?")
    st.caption(f"Модель ранжирует {num(len(test))} наблюдения по убыванию риска. Одна консультация соответствует одному приглашению.")
    k=st.slider("Число приглашений",1,len(test),report["rule"]["flagged"],step=1)
    flags=top_k(probs,k)
    b=measures(test.risk,flags)
    metrics([("Приглашений",num(k)),("Выявлено случаев",num(b["tp"])),("Ложных сигналов",num(b["fp"])),("Полнота",pct(b["recall"]))])
    a=report["rule"]
    st.write(f'Если приглашать всех, кто не сдал первую работу, получится {a["flagged"]} приглашения. Правило выявит {a["tp"]} случаев. При том же лимите модель выявит {report["same_limit"]["tp"]}.')
    tab=pd.DataFrame({"Запись":range(1,len(test)+1),"Курс":test.module.to_numpy(),
                      "Риск, %":(probs*100).round(2),"Первая работа":test.submitted.map({0:"Не сдана",1:"Сдана"}).to_numpy(),
                      "Активных дней":test[FEATURES[:6]].sum(axis=1).to_numpy()})
    selected=tab[flags].sort_values("Риск, %",ascending=False,kind="stable")
    st.dataframe(selected,hide_index=True,height=220,width="stretch")
    st.download_button("Скачать список CSV",selected.to_csv(index=False,sep=";",decimal=",").encode("utf-8-sig"),"consultations.csv","text/csv")
    st.caption("Номера строк служат только для демонстрации. Реальных имён в таблице нет.")

with quality:
    st.subheader("Проверка на следующем осеннем наборе")
    st.caption(f"Обучение на {num(n_train)} записях 2013 года. Тест на {num(len(test))} записях 2014 года, включая {num(int(test.risk.sum()))} неуспешных исхода.")
    val=st.slider("Порог риска, %",10,90,50,5)
    item=measures(test.risk,probs>=val/100)
    metrics([("Полнота",pct(item["recall"])),("Точность сигналов",pct(item["precision"])),("F1",f'{item["f1"]:.3f}'.replace(".",",")),("ROC AUC",f'{report["auc"]:.3f}'.replace(".",","))])
    c1,c2=st.columns([1.3,1],gap="large")
    with c1:
        st.subheader("Прогноз и фактический исход")
        st.table(pd.DataFrame({"Решение":["Пригласить","Не приглашать"],"Неуспешный":[item["tp"],item["fn"]],"Успешный":[item["fp"],item["tn"]]}),hide_index=True)
    with c2:
        st.subheader("Как читать результат")
        st.write(f'При пороге {val} % приглашение получили бы {num(item["flagged"])} чел. Модель выявила {num(item["tp"])} из {num(int(test.risk.sum()))} неуспешных исходов. Пропущено {num(item["fn"])}.')
        st.caption("Чем ниже порог, тем больше приглашений. ROC AUC оценивает ранжирование при всех порогах.")
    with st.expander("Данные, модель и ограничения"):
        st.write("Пять курсов Open University. Семь признаков включают число активных дней на каждой из шести недель и факт сдачи первой письменной работы. Оценки за работу и личные данные в модель не входят.")
        st.write("Логистическая регрессия со стандартизацией по обучающей выборке и L2-регуляризацией. Для переноса на другую программу нужна отдельная проверка.")
        st.dataframe(pd.read_csv(ROOT/"results/thresholds.csv").round(3),hide_index=True)
    st.download_button("Скачать результаты тестирования CSV",(ROOT/"results/predictions.csv").read_bytes(),"test.csv","text/csv")
