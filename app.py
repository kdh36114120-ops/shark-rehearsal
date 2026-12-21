import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="샤크 리허설", page_icon="🦈", layout="wide")

# =========================================================
# 1. 로그인 (비밀번호: kmis)
# =========================================================
if "login" not in st.session_state:
    st.session_state.login = False

if st.session_state.login == False:
    st.title("🦈 샤크 리허설")
    st.caption("첫 투자 협상을 연습하는 데이터 시뮬레이터")
    pw = st.text_input("비밀번호를 입력하세요", type="password")
    if st.button("로그인"):
        if pw == "kmis":
            st.session_state.login = True
            st.rerun()
        else:
            st.error("비밀번호가 틀렸습니다.")
    st.stop()

# =========================================================
# 2. 데이터 불러오기 + 전처리
# =========================================================
업종_한글 = {"Food and Beverage": "식품·음료", "Lifestyle/Home": "생활·홈",
          "Fashion/Beauty": "패션·뷰티", "Fitness/Sports/Outdoors": "피트니스·스포츠",
          "Children/Education": "육아·교육", "Health/Wellness": "헬스·웰니스",
          "Technology/Software": "기술·소프트웨어", "Pet Products": "반려동물",
          "Business Services": "비즈니스 서비스", "Media/Entertainment": "미디어·엔터",
          "Uncertain/Other": "기타", "Electronics": "전자기기",
          "Automotive": "자동차", "Green/CleanTech": "친환경·클린테크",
          "Liquor/Alcohol": "주류", "Travel": "여행"}

# 투자자 유형: 샤크탱크 투자자 6명의 실제 투자 기록을 보고 성향이 비슷한 사람끼리 묶음
투자자유형 = {
    "🏷️ 소액·고지분형": {"멤버": ["Barbara Corcoran", "Daymond John"],
                    "특징": "적은 금액(중앙값 10만$)에 지분을 많이(20~25%) 받는다",
                    "준비": "지분을 더 달라고 할 가능성이 크다. 내줄 수 있는 지분 상한선을 미리 정하자"},
    "🚀 대형·공동투자형": {"멤버": ["Mark Cuban"],
                    "특징": "투자 건수가 가장 많고, 30만$ 이상 대형 투자와 공동 투자 비중이 높다",
                    "준비": "큰 금액을 요청한다면 우선 공략. 다른 투자자와 나눠 받는 안도 준비하자"},
    "🛒 생활·소비재 집중형": {"멤버": ["Lori Greiner"],
                     "특징": "생활·홈 업종 투자 비중이 가장 높고(24%), 받는 지분은 낮은 편(12.5%)",
                     "준비": "생활용품·소비재라면 우선 공략. 대중성과 판매 계획을 강조하자"},
    "📜 조건 설계형": {"멤버": ["Kevin O Leary"],
                  "특징": "로열티(18%)·대출(12%) 조건을 붙이는 비율이 가장 높고, 투자율은 가장 낮다",
                  "준비": "지분 대신 로열티를 제안받을 수 있다. 받아들일 수 있는 로열티 기준을 미리 계산하자"},
    "🎯 선별 투자형": {"멤버": ["Robert Herjavec"],
                  "특징": "투자율이 낮은 편(12%)이고 투자 업종이 고르게 퍼져 있다",
                  "준비": "업종보다 사업 자체의 숫자로 설득해야 한다. 매출·성장 근거를 준비하자"},
}

구간경계 = [0, 600000, 1300000, 2500000, 5000000, 1000000000]
구간이름 = ["60만$ 이하", "60만~130만$", "130만~250만$", "250만~500만$", "500만$ 초과"]
지분경계 = [0, 10, 20, 100]
지분이름 = ["10% 이하", "10~20%", "20% 초과"]


@st.cache_data
def 데이터_불러오기():
    df = pd.read_csv("Shark_Tank_US_dataset.csv")
    df = df[df["Got Deal"].notna() & df["Original Ask Amount"].notna()].copy()
    df["업종"] = df["Industry"].map(업종_한글)
    df["기업가치구간"] = pd.cut(df["Valuation Requested"], 구간경계, labels=구간이름)
    df["지분구간"] = pd.cut(df["Original Offered Equity"], 지분경계, labels=지분이름)
    # 역제안 비율 = 실제 딜 기업가치 ÷ 처음 요청한 기업가치 (딜이 성사된 경우만)
    df["역제안비율"] = df["Deal Valuation"] / df["Valuation Requested"]
    df.loc[df["Got Deal"] == 0, "역제안비율"] = np.nan
    df.loc[df["Deal Valuation"] <= 0, "역제안비율"] = np.nan
    return df


전체 = 데이터_불러오기()
딜 = 전체[전체["역제안비율"].notna()]


def 달러(x):
    return f"${x:,.0f}"


def 비율목록(구간):
    # 같은 기업가치 구간에서 과거에 성사된 딜의 역제안 비율 (1보다 크면 1로)
    return 딜[딜["기업가치구간"] == 구간]["역제안비율"].clip(upper=1.0)


# =========================================================
# 3. 사이드바: 내 피칭 카드 (모든 탭이 같이 사용)
# =========================================================
st.sidebar.header("📝 내 피칭 카드")
회사명 = st.sidebar.text_input("회사 이름", "우리 회사")
업종목록 = list(업종_한글.values())
내업종 = st.sidebar.selectbox("업종", 업종목록, index=0)
요청금액 = st.sidebar.number_input("투자 요청 금액 ($)", min_value=10000, max_value=5000000,
                               value=200000, step=10000)
제안지분 = st.sidebar.slider("내가 주려는 지분 (%)", 1, 50, 10)
팀여부 = st.sidebar.radio("창업자 구성", ["혼자", "팀"], horizontal=True)

내기업가치 = 요청금액 / (제안지분 / 100)
내구간 = pd.cut([내기업가치], 구간경계, labels=구간이름)[0]
내지분구간 = pd.cut([제안지분], 지분경계, labels=지분이름)[0]

st.sidebar.metric("내가 요청한 기업가치", 달러(내기업가치))
st.sidebar.caption(f"기업가치 = 요청 금액 ÷ 지분 = {달러(요청금액)} ÷ {제안지분}%")

# =========================================================
# 4. 화면 구성
# =========================================================
st.title("🦈 샤크 리허설")
st.caption("실제 투자 피칭 1,481건으로 만든 첫 투자 협상 연습장")

탭1, 탭2, 탭3, 탭4, 탭5, 탭6, 탭7 = st.tabs(
    ["🏠 소개", "🎯 조건 진단", "🤝 협상 연습", "🧭 투자자 유형",
     "🔍 닮은꼴 피칭", "📊 인사이트", "🧪 모델 검증"])

# ---------------------------------------------------------
# 탭1. 소개
# ---------------------------------------------------------
with 탭1:
    st.subheader("첫 투자 협상, 실전 전에 연습해 보세요")
    st.write("처음 투자를 받는 창업자는 **얼마를, 지분 몇 %에** 요청해야 할지 모릅니다. "
             "투자자가 조건을 깎아서 다시 제안하면(역제안) 어디까지 버텨야 할지도 모릅니다. "
             "샤크 리허설은 미국 투자 오디션 프로그램 **Shark Tank**의 실제 피칭 데이터로 "
             "이 협상을 미리 연습하게 해 줍니다.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("분석한 피칭", f"{len(전체):,}건")
    c2.metric("투자 성사율", f"{전체['Got Deal'].mean() * 100:.1f}%")
    c3.metric("요청 조건 그대로 성사", f"{(딜['역제안비율'] >= 0.99).mean() * 100:.0f}%")
    c4.metric("역제안 기업가치 (중앙값)", f"요청의 {딜['역제안비율'].median() * 100:.0f}%")

    st.info("💡 핵심 발견: 투자가 성사된 딜의 **82%는 요청 조건이 깎였습니다.** "
            "보통 투자 금액은 그대로 두고 **지분을 더 달라고** 합니다. "
            "그래서 '깎일 것을 알고 협상하는 연습'이 필요합니다.")

    st.markdown("""
**사용 방법**
1. 왼쪽 **내 피칭 카드**에 업종, 요청 금액, 지분을 입력합니다.
2. **🎯 조건 진단**: 내 조건이 과거 피칭과 비교해 어느 위치인지 확인합니다.
3. **🤝 협상 연습**: 가상 투자자의 역제안에 수락, 재역제안, 거절로 대응해 봅니다.
4. **🧭 투자자 유형**, **🔍 닮은꼴 피칭**으로 어떤 투자자를, 어떻게 설득할지 준비합니다.

**이런 분들께**: 첫 투자를 준비하는 창업자, 대학 창업동아리, 데모데이를 운영하는 액셀러레이터
""")
    st.caption("데이터: Kaggle 'Shark Tank US dataset' (Satya Thirumani), 시즌 1~17. "
               "미국 TV 프로그램 데이터라서 한국 투자 시장과는 차이가 있을 수 있습니다. "
               "연습용 참고 자료로 사용하세요.")

# ---------------------------------------------------------
# 탭2. 조건 진단
# ---------------------------------------------------------
with 탭2:
    st.subheader(f"🎯 {회사명}의 조건 진단")
    같은업종 = 전체[전체["업종"] == 내업종]
    업종중앙값 = 같은업종["Valuation Requested"].median()
    내위치 = (같은업종["Valuation Requested"] < 내기업가치).mean() * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("내 기업가치", 달러(내기업가치))
    c2.metric(f"{내업종} 업종 중앙값", 달러(업종중앙값))
    c3.metric("나보다 낮게 요청한 피칭", f"{내위치:.0f}%",
              help="100%에 가까울수록 같은 업종에서 높은 기업가치를 요청한 것")

    if len(같은업종) < 30:
        st.warning(f"⚠️ {내업종} 업종은 과거 피칭이 {len(같은업종)}건뿐이라 숫자를 참고만 하세요.")

    st.markdown("#### 📈 과거 비슷한 조건의 성사율 (참고용)")
    a, b, c = st.columns(3)
    a.metric(f"업종: {내업종} ({len(같은업종)}건)", f"{같은업종['Got Deal'].mean() * 100:.0f}%")
    지분같은 = 전체[전체["지분구간"] == 내지분구간]
    b.metric(f"지분: {내지분구간} ({len(지분같은)}건)", f"{지분같은['Got Deal'].mean() * 100:.0f}%")
    구간같은 = 전체[전체["기업가치구간"] == 내구간]
    c.metric(f"기업가치: {내구간} ({len(구간같은)}건)", f"{구간같은['Got Deal'].mean() * 100:.0f}%")
    st.caption("※ 성사 여부는 조건만으로는 거의 예측되지 않습니다 (🧪 모델 검증 탭 참고). "
               "성사율은 '과거에 이랬다'는 참고 정보입니다.")

    st.markdown("#### 🤝 예상 역제안 범위")
    비율 = 비율목록(내구간)
    낮음, 보통, 높음 = 비율.quantile(0.25), 비율.median(), 비율.quantile(0.75)
    st.write(f"과거 **{내구간}** 구간에서 성사된 딜 {len(비율)}건을 보면, 투자자는 보통 "
             f"기업가치를 요청의 **{낮음 * 100:.0f}~{높음 * 100:.0f}%** 수준으로 깎았습니다.")
    범위표 = pd.DataFrame({
        "상황": ["많이 깎일 때 (하위 25%)", "보통 (중앙값)", "적게 깎일 때 (상위 25%)"],
        "기업가치": [달러(내기업가치 * 낮음), 달러(내기업가치 * 보통), 달러(내기업가치 * 높음)],
        "같은 금액이면 줘야 할 지분": [f"{min(제안지분 / 낮음, 100):.1f}%", f"{min(제안지분 / 보통, 100):.1f}%",
                             f"{min(제안지분 / 높음, 100):.1f}%"]})
    st.dataframe(범위표, hide_index=True, width="stretch")

    st.markdown("#### 지분 구간별 성사율")
    지분표 = 전체.groupby("지분구간", observed=True)["Got Deal"].mean().reset_index()
    지분표["성사율(%)"] = (지분표["Got Deal"] * 100).round(1)
    지분표["지분구간"] = 지분표["지분구간"].astype(str)
    그래프 = alt.Chart(지분표).mark_bar().encode(
        x=alt.X("지분구간:N", sort=지분이름, title="처음 제안한 지분"),
        y=alt.Y("성사율(%):Q"),
        color=alt.condition(alt.datum.지분구간 == str(내지분구간),
                            alt.value("#E4572E"), alt.value("#9BB1C8")),
        tooltip=["지분구간", "성사율(%)"]).properties(height=260)
    st.altair_chart(그래프, width="stretch")
    st.caption("주황색 막대가 내 조건입니다. 지분을 많이 준다고 성사율이 올라가지는 않았습니다.")

# ---------------------------------------------------------
# 탭3. 협상 연습 (핵심 기능)
# ---------------------------------------------------------
with 탭3:
    st.subheader("🤝 협상 연습")
    st.write("가상의 투자자가 과거 실제 딜의 역제안 패턴대로 조건을 깎아서 제안합니다. "
             "**수락, 재역제안, 거절** 중 하나를 골라 보세요. 매번 다른 상황이 나옵니다.")
    st.caption("🎭 투자자와 대사는 연습용 가상 인물입니다. 투자자가 관심을 보였다는 상황에서 시작합니다.")

    난이도 = st.radio("투자자 성향", ["😊 후한 투자자", "😐 보통 투자자", "😠 깐깐한 투자자"],
                   index=1, horizontal=True)

    if "협상" not in st.session_state:
        st.session_state.협상 = None

    if st.button("🎬 협상 시작 (다시 하기)", type="primary"):
        비율 = 비율목록(내구간)
        if 난이도 == "😊 후한 투자자":
            비율 = 비율[비율 >= 비율.median()]
        elif 난이도 == "😠 깐깐한 투자자":
            비율 = 비율[비율 <= 비율.median()]
        뽑은비율 = 비율.sample(1).iloc[0]          # 과거 딜 하나의 역제안 비율을 무작위로 뽑기
        뽑은비율 = max(뽑은비율, 0.25)
        투자자지분 = round(min(제안지분 / 뽑은비율, 90), 1)

        같은업종딜 = 딜[딜["업종"] == 내업종]
        로열티확률 = (같은업종딜["Royalty Deal"] == "yes").mean() if len(같은업종딜) > 0 else 0
        st.session_state.협상 = {"투자자지분": 투자자지분, "로열티": np.random.rand() < 로열티확률,
                              "단계": "첫제안", "기록": [], "최종지분": None,
                              "요청금액": 요청금액, "제안지분": 제안지분, "구간": 내구간}

    협상 = st.session_state.협상
    if 협상 is None:
        st.info("👆 버튼을 눌러 협상을 시작하세요.")
    elif 협상["요청금액"] != 요청금액 or 협상["제안지분"] != 제안지분:
        st.warning("피칭 카드 조건이 바뀌었습니다. '협상 시작'을 다시 눌러 주세요.")
    else:
        투자자지분 = 협상["투자자지분"]
        투자자가치 = 요청금액 / (투자자지분 / 100)

        st.markdown(f"**🙋 {회사명}:** {달러(요청금액)}에 지분 {제안지분}%를 드리겠습니다. "
                    f"(기업가치 {달러(내기업가치)})")
        그대로 = 투자자지분 <= 제안지분     # 요청 조건 그대로 받아들인 경우 (과거 딜의 18%)
        if 그대로:
            말 = f"**🦈 투자자:** 좋습니다! **{달러(요청금액)}에 지분 {제안지분}%**, 요청하신 조건 그대로 투자하죠."
        else:
            말 = (f"**🦈 투자자:** 아이템은 마음에 듭니다. 하지만 기업가치 {달러(내기업가치)}는 높아요. "
                 f"**{달러(요청금액)}에 지분 {투자자지분}%** (기업가치 {달러(투자자가치)})라면 투자하겠습니다.")
        if 협상["로열티"]:
            말 += " 그리고 투자금을 회수할 때까지 **매출 일부를 로열티**로 받는 조건을 붙이죠."
        st.markdown(말)
        for 줄 in 협상["기록"]:
            st.markdown(줄)

        if 협상["단계"] in ["첫제안", "최종제안"]:
            선택 = st.radio("어떻게 대응할까요?",
                          ["✅ 수락", "🔁 재역제안", "❌ 거절"] if 협상["단계"] == "첫제안" and not 그대로
                          else ["✅ 수락", "❌ 거절"], horizontal=True)

            if 선택 == "🔁 재역제안":
                내재역제안 = st.slider("내가 다시 제안할 지분 (%)", float(제안지분),
                                   float(투자자지분), float(round((제안지분 + 투자자지분) / 2, 1)), 0.5, format="%.1f")
                # 수락 확률 = 투자자 제안 이상으로 성사된 과거 딜 중, 내 재역제안 이상으로 성사된 비율
                비율 = 비율목록(협상["구간"])
                투자자비율 = 제안지분 / 투자자지분
                내비율 = 제안지분 / 내재역제안
                분모 = (비율 >= 투자자비율).mean()
                수락확률 = (비율 >= 내비율).mean() / 분모 if 분모 > 0 else 0
                st.metric("과거 데이터로 본 수락 가능성", f"{수락확률 * 100:.0f}%")
                st.caption("가정: 투자자는 과거에 실제로 성사된 범위 안의 조건이면 받아들인다. 그 범위에서 이 조건 이상으로 성사된 딜의 비율로 계산한 추정치입니다.")

            if st.button("대응하기"):
                if 선택 == "✅ 수락":
                    협상["최종지분"] = 투자자지분
                    협상["단계"] = "끝"
                elif 선택 == "❌ 거절":
                    협상["기록"].append("**🙋 나:** 죄송하지만 그 조건은 어렵습니다.")
                    협상["단계"] = "끝"
                else:
                    협상["기록"].append(f"**🙋 나:** 지분 {내재역제안}%는 어떨까요?")
                    if np.random.rand() < 수락확률:
                        협상["기록"].append(f"**🦈 투자자:** 좋습니다. 지분 {내재역제안}%로 하죠! 🤝")
                        협상["최종지분"] = 내재역제안
                        협상["단계"] = "끝"
                    else:
                        협상["기록"].append(f"**🦈 투자자:** 그건 안 되겠네요. 제 조건(지분 {투자자지분}%)이 "
                                          "최종 제안입니다.")
                        협상["단계"] = "최종제안"
                st.rerun()

        else:
            st.divider()
            if 협상["최종지분"] is None:
                st.error("❌ 협상 결렬: 이번에는 투자를 받지 못했습니다.")
                st.write(f"참고로 과거 이 구간에서 성사된 딜의 절반은 기업가치가 요청의 "
                         f"{비율목록(협상['구간']).median() * 100:.0f}% 이하로 정해졌습니다. "
                         f"지분 {투자자지분}%가 정말 받아들일 수 없는 조건이었는지 다시 생각해 보세요.")
            else:
                최종가치 = 요청금액 / (협상["최종지분"] / 100)
                최종비율 = 최종가치 / 내기업가치
                상위 = (비율목록(협상["구간"]) > 최종비율).mean() * 100
                st.success(f"🤝 딜 성사! {달러(요청금액)}에 지분 {협상['최종지분']}%")
                c1, c2, c3 = st.columns(3)
                c1.metric("최종 기업가치", 달러(최종가치), f"{(최종비율 - 1) * 100:.0f}% (요청 대비)")
                c2.metric("과거 같은 구간 딜과 비교", f"상위 {max(상위, 1):.0f}%")
                if 상위 <= 25:
                    등급 = "🏆 협상 고수"
                elif 상위 <= 50:
                    등급 = "👍 평균 이상"
                else:
                    등급 = "📚 더 연습해요"
                c3.metric("협상 등급", 등급)
                if 협상["로열티"]:
                    st.caption("※ 로열티 조건이 붙어 있어 실제 부담은 지분보다 클 수 있습니다.")

# ---------------------------------------------------------
# 탭4. 투자자 유형 매칭
# ---------------------------------------------------------
with 탭4:
    st.subheader(f"🧭 {내업종} 업종에 맞는 투자자 유형")
    st.write("샤크탱크 투자자 6명의 실제 투자 기록을 5가지 유형으로 묶었습니다. "
             "같은 업종 피칭에 출연했을 때 실제로 투자한 비율로 어떤 유형이 잘 맞는지 비교합니다.")
    같은업종 = 전체[전체["업종"] == 내업종]
    행들 = []
    for 유형, 정보 in 투자자유형.items():
        출연수 = 0
        금액목록 = []
        for 영문 in 정보["멤버"]:
            출연 = 같은업종[같은업종[영문 + " Present"] == 1]
            투자 = 출연[출연[영문 + " Investment Amount"].notna()]
            출연수 += len(출연)
            금액목록.append(투자[영문 + " Investment Amount"])
        금액 = pd.concat(금액목록)
        if 출연수 == 0:
            continue
        중앙값 = 금액.median()
        if pd.isna(중앙값):
            규모 = "-"
        elif 요청금액 > 중앙값 * 2:
            규모 = "평소보다 큼"
        elif 요청금액 < 중앙값 / 2:
            규모 = "평소보다 작음"
        else:
            규모 = "평소 규모"
        행들.append({"투자자 유형": 유형, "특징": 정보["특징"], "투자율": len(금액) / 출연수,
                   "투자 금액 중앙값": 달러(중앙값) if pd.notna(중앙값) else "-", "내 요청 금액": 규모})
    매칭 = pd.DataFrame(행들).sort_values("투자율", ascending=False)

    if len(매칭) > 0:
        최고 = 매칭.iloc[0]
        st.success(f"🥇 가장 잘 맞는 유형: **{최고['투자자 유형']}** (이 업종 투자율 {최고['투자율'] * 100:.0f}%)")
        st.info(f"💡 협상 준비 포인트: {투자자유형[최고['투자자 유형']]['준비']}")
        st.dataframe(매칭, hide_index=True, width="stretch",
                     column_config={"투자율": st.column_config.ProgressColumn(
                         "투자율", format="percent", min_value=0, max_value=0.5)})
        st.caption("투자율 = 이 업종 피칭에 출연했을 때 실제로 투자한 비율. "
                   "실제 투자자를 만날 때는 그 투자자의 과거 투자 기록을 보고 어느 유형에 가까운지 판단해 활용하세요.")
        with st.expander("유형을 만든 근거 (샤크탱크 투자자)"):
            for 유형, 정보 in 투자자유형.items():
                st.write(f"{유형}: {', '.join(정보['멤버'])}")
    if len(같은업종) < 30:
        st.warning("⚠️ 이 업종은 피칭 수가 적어 순위가 쉽게 바뀔 수 있습니다.")

# ---------------------------------------------------------
# 탭5. 닮은꼴 피칭
# ---------------------------------------------------------
with 탭5:
    st.subheader("🔍 나와 비슷했던 과거 피칭")
    st.write("같은 업종에서 기업가치와 지분이 가장 비슷했던 피칭 5개입니다.")
    후보 = 전체[전체["업종"] == 내업종].copy()
    # 거리 = 기업가치 차이(로그) + 지분 차이(10%p를 1로)
    후보["거리"] = (np.log10(후보["Valuation Requested"]) - np.log10(내기업가치)).abs() \
        + (후보["Original Offered Equity"] - 제안지분).abs() / 10
    닮은꼴 = 후보.sort_values("거리").head(5)

    if len(닮은꼴) > 0 and 닮은꼴["거리"].iloc[0] > 0.5:
        st.warning("⚠️ 아주 비슷한 피칭은 없었습니다. 참고용으로만 보세요.")

    for _, 행 in 닮은꼴.iterrows():
        if 행["Got Deal"] == 1:
            결과 = (f"✅ 성사 — {달러(행['Total Deal Amount'])}에 지분 {행['Total Deal Equity']:.1f}% "
                  f"(기업가치 {달러(행['Deal Valuation'])})")
            if 행["Royalty Deal"] == "yes":
                결과 += " + 로열티"
        else:
            결과 = "❌ 결렬"
        with st.container(border=True):
            st.markdown(f"**{행['Startup Name']}** · 시즌 {int(행['Season Number'])} · {행['Business Description']}")
            st.write(f"요청: {달러(행['Original Ask Amount'])}에 지분 {행['Original Offered Equity']:.0f}% "
                     f"(기업가치 {달러(행['Valuation Requested'])})")
            st.write(결과)

    성사수 = int(닮은꼴["Got Deal"].sum())
    st.info(f"비슷한 피칭 5건 중 {성사수}건이 성사됐습니다.")

# ---------------------------------------------------------
# 탭6. 인사이트
# ---------------------------------------------------------
with 탭6:
    st.subheader("📊 데이터에서 찾은 협상 인사이트")
    왼쪽, 오른쪽 = st.columns(2)

    with 왼쪽:
        st.markdown("**① 요청이 클수록 더 많이 깎인다**")
        표1 = 딜.groupby("기업가치구간", observed=True)["역제안비율"].median().reset_index()
        표1["역제안 비율(%)"] = (표1["역제안비율"] * 100).round(0)
        표1["기업가치구간"] = 표1["기업가치구간"].astype(str)
        st.altair_chart(alt.Chart(표1).mark_bar(color="#1F4E79").encode(
            x=alt.X("기업가치구간:N", sort=구간이름, title="요청 기업가치", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("역제안 비율(%):Q", title="딜 기업가치 ÷ 요청 (%)"),
            tooltip=["기업가치구간", "역제안 비율(%)"]).properties(height=260),
            width="stretch")

        st.markdown("**③ 업종별 성사율**")
        표3 = 전체.groupby("업종")["Got Deal"].agg(["mean", "count"]).reset_index()
        표3 = 표3[표3["count"] >= 30]
        표3["성사율(%)"] = (표3["mean"] * 100).round(1)
        st.altair_chart(alt.Chart(표3).mark_bar(color="#9BB1C8").encode(
            x=alt.X("성사율(%):Q"), y=alt.Y("업종:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=["업종", "성사율(%)", "count"]).properties(height=330),
            width="stretch")
        st.caption("피칭이 30건 이상인 업종만 표시했습니다.")

    with 오른쪽:
        st.markdown("**② 역제안 비율 분포**")
        분포 = pd.DataFrame({"역제안 비율(%)": (딜["역제안비율"].clip(upper=1.5) * 100)})
        st.altair_chart(alt.Chart(분포).mark_bar(color="#E4572E").encode(
            x=alt.X("역제안 비율(%):Q", bin=alt.Bin(step=10), title="딜 기업가치 ÷ 요청 (%)"),
            y=alt.Y("count()", title="딜 수")).properties(height=260),
            width="stretch")
        st.caption("100%에 있는 막대가 '요청 그대로 성사'입니다. 대부분은 40~70%에 모여 있습니다.")

        st.markdown("**④ 시즌별 성사율**")
        표4 = 전체.groupby("Season Number")["Got Deal"].mean().reset_index()
        표4["성사율(%)"] = (표4["Got Deal"] * 100).round(1)
        st.altair_chart(alt.Chart(표4).mark_line(point=True, color="#1F4E79").encode(
            x=alt.X("Season Number:O", title="시즌"), y=alt.Y("성사율(%):Q")).properties(height=260),
            width="stretch")
        st.caption("최근 시즌일수록 성사율이 높습니다. 방송 시기의 영향도 있다는 뜻입니다.")

# ---------------------------------------------------------
# 탭7. 모델 검증
# ---------------------------------------------------------
@st.cache_resource
def 모델_검증():
    # (1) 성사 여부 예측: 조건만으로 투자 성사를 맞힐 수 있을까?
    X = pd.DataFrame({"요청금액(log)": np.log10(전체["Original Ask Amount"]),
                      "지분": 전체["Original Offered Equity"],
                      "기업가치(log)": np.log10(전체["Valuation Requested"]),
                      "팀": 전체["Multiple Entrepreneurs"].fillna(0)})
    X = pd.concat([X, pd.get_dummies(전체["업종"], dtype=int)], axis=1)
    y = 전체["Got Deal"]
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=1, stratify=y)
    X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5,
                                                        random_state=1, stratify=y_temp)
    검증점수 = []
    for d in range(1, 11):
        tree = DecisionTreeClassifier(max_depth=d, random_state=1).fit(X_train, y_train)
        검증점수.append(tree.score(X_valid, y_valid))
    최적깊이 = 검증점수.index(max(검증점수)) + 1
    tree = DecisionTreeClassifier(max_depth=최적깊이, random_state=1).fit(X_train, y_train)
    scaler = StandardScaler().fit(X_train)
    ann = MLPClassifier(hidden_layer_sizes=(10,), max_iter=2000, random_state=1)
    ann.fit(scaler.transform(X_train), y_train)
    logit = LogisticRegression(max_iter=2000).fit(scaler.transform(X_train), y_train)
    분류결과 = pd.DataFrame({
        "방법": ["모두 '성사'로 찍기 (기준선)", f"의사결정나무 (깊이 {최적깊이})", "인공신경망", "로지스틱 회귀"],
        "정확도(%)": [y_test.mean() * 100, tree.score(X_test, y_test) * 100,
                   ann.score(scaler.transform(X_test), y_test) * 100,
                   logit.score(scaler.transform(X_test), y_test) * 100]})

    # (2) 역제안 크기 예측: 투자자가 기업가치를 얼마나 깎을지 맞힐 수 있을까?
    D = 딜.copy()
    X2 = pd.DataFrame({"기업가치(log)": np.log10(D["Valuation Requested"]),
                       "요청금액(log)": np.log10(D["Original Ask Amount"]),
                       "지분": D["Original Offered Equity"]})
    X2 = pd.concat([X2, pd.get_dummies(D["업종"], dtype=int)], axis=1)
    y2 = D["역제안비율"].clip(upper=1.5)
    X2_train, X2_temp, y2_train, y2_temp = train_test_split(X2, y2, test_size=0.4, random_state=1)
    X2_valid, X2_test, y2_valid, y2_test = train_test_split(X2_temp, y2_temp, test_size=0.5, random_state=1)

    def 오차(예측):  # 기업가치 예측이 실제와 몇 % 차이 나는지 (중앙값)
        return np.median(np.abs(np.array(예측) / y2_test.values - 1)) * 100

    구간별 = D.loc[X2_train.index].groupby("기업가치구간", observed=True)["역제안비율"].median()
    규칙예측 = D.loc[X2_test.index, "기업가치구간"].map(구간별).astype(float)
    tree2 = DecisionTreeRegressor(max_depth=3, random_state=1).fit(X2_train, y2_train)
    scaler2 = StandardScaler().fit(X2_train)
    ann2 = MLPRegressor(hidden_layer_sizes=(10,), max_iter=3000, random_state=1)
    ann2.fit(scaler2.transform(X2_train), y2_train)
    회귀결과 = pd.DataFrame({
        "방법": ["구간별 중앙값 규칙 (앱에서 사용)", "의사결정나무 회귀", "인공신경망 회귀"],
        "예측 오차 중앙값(%)": [오차(규칙예측), 오차(tree2.predict(X2_test)),
                          오차(ann2.predict(scaler2.transform(X2_test)))]})
    return 분류결과, 회귀결과, len(X_train), len(X_valid), len(X_test)


with 탭7:
    st.subheader("🧪 AI 모델로 정말 예측할 수 있을까?")
    st.write("앱을 만들기 전에 두 가지를 모델로 시험했습니다. 데이터는 학습 60%, 검증 20%, 테스트 20%로 나눴습니다.")
    분류결과, 회귀결과, n1, n2, n3 = 모델_검증()

    st.markdown("#### ① 투자 성사 여부 예측")
    st.caption(f"학습 {n1}건 · 검증 {n2}건 · 테스트 {n3}건 / 입력: 요청 금액, 지분, 기업가치, 팀 여부, 업종")
    보기1 = 분류결과.copy()
    보기1["정확도(%)"] = 보기1["정확도(%)"].round(1)
    막대 = alt.Chart(보기1).mark_bar().encode(
        x=alt.X("정확도(%):Q", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("방법:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
        color=alt.condition(alt.datum.방법 == "모두 '성사'로 찍기 (기준선)",
                            alt.value("#9BB1C8"), alt.value("#1F4E79")),
        tooltip=["방법", "정확도(%)"])
    글자 = 막대.mark_text(align="left", dx=5).encode(text="정확도(%):Q", color=alt.value("#333333"))
    st.altair_chart((막대 + 글자).properties(height=220), width="stretch")
    st.warning("➡️ 어떤 모델도 '무조건 성사'라고 찍는 것보다 뚜렷하게 낫지 않았습니다. "
               "투자 성사는 제품과 발표 실력에 달려 있고, 그 정보는 데이터에 없기 때문입니다. "
               "그래서 이 앱은 성사 확률을 '예측'하지 않고 과거 성사율을 '참고'로만 보여줍니다.")

    st.markdown("#### ② 역제안 크기 예측")
    보기2 = 회귀결과.copy()
    보기2["예측 오차 중앙값(%)"] = 보기2["예측 오차 중앙값(%)"].round(1)
    st.dataframe(보기2, hide_index=True, width="stretch")
    st.info("➡️ 복잡한 모델보다 '요청 기업가치 구간별로 과거에 얼마나 깎였는지'라는 단순한 규칙이 "
            "가장 잘 맞았습니다. 그래서 협상 연습은 이 구간별 과거 분포를 사용합니다. "
            "다만 오차가 20%대라서, 한 번의 숫자보다 '범위'로 보는 것이 맞습니다.")
