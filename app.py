import streamlit as st
import matplotlib
matplotlib.use("Agg")   # 云端无图形后端，必须放在plt import之前
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from io import StringIO, BytesIO
import requests

# ===================== 全局绘图配置（云端无中文字体，全部英文） =====================
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.25
plt.rcParams['font.family'] = "Arial"

# 四川城市气象库
city_env = {
    "成都市": {"precip": 950, "temp_sum": 3400},
    "绵阳市": {"precip": 880, "temp_sum": 3250},
    "德阳市": {"precip": 920, "temp_sum": 3320},
    "遂宁市": {"precip": 980, "temp_sum": 3480},
    "盐亭县": {"precip": 860, "temp_sum": 3180},
    "南充市": {"precip": 1020, "temp_sum": 3520},
    "达州市": {"precip": 1100, "temp_sum": 3600},
    "泸州市": {"precip": 1150, "temp_sum": 3750},
    "宜宾市": {"precip": 1080, "temp_sum": 3680},
    "广安市": {"precip": 1040, "temp_sum": 3550},
    "巴中市": {"precip": 1200, "temp_sum": 3300},
    "乐山市": {"precip": 1240, "temp_sum": 3620}
}

# 城市经纬度，用于Open‑Meteo
city_lat_lon = {
    "成都市": {"lat": 30.67, "lon": 104.07},
    "绵阳市": {"lat": 31.47, "lon": 104.75},
    "德阳市": {"lat": 31.13, "lon": 104.37},
    "遂宁市": {"lat": 30.52, "lon": 105.58},
    "盐亭县": {"lat": 31.22, "lon": 105.37},
    "南充市": {"lat": 30.84, "lon": 106.08},
    "达州市": {"lat": 31.21, "lon": 107.50},
    "泸州市": {"lat": 28.88, "lon": 105.44},
    "宜宾市": {"lat": 28.75, "lon": 104.64},
    "广安市": {"lat": 30.48, "lon": 106.63},
    "巴中市": {"lat": 31.87, "lon": 106.74},
    "乐山市": {"lat": 29.56, "lon": 103.75}
}

# =========品种参数=========
variety_param = {
    "水稻": {
        "常规稻": {"default_yield": 410, "default_price": 2.40, "drought_coef": 0.36, "pest_coef": 0.46},
        "杂交稻": {"default_yield": 480, "default_price": 2.70, "drought_coef": 0.30, "pest_coef": 0.40}
    },
    "玉米": {
        "甜玉米": {"default_yield": 420, "default_price": 3.20, "drought_coef": 0.40, "pest_coef": 0.44},
        "糯玉米": {"default_yield": 450, "default_price": 2.90, "drought_coef": 0.39, "pest_coef": 0.42}
    }
}
crop_variety_list = {
    "水稻": ["常规稻", "杂交稻"],
    "玉米": ["甜玉米", "糯玉米"]
}

st.set_page_config(
    page_title="小农户产量收益双目标可解释助农决策智能体",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_keys = ["drought_risk", "pest_risk", "crop_sel", "variety_sel", "base_yield", "sale_price",
             "drought_coef", "pest_coef", "has_run", "res_table", "scheme_data", "farm_advice", "risk_level"]
for k in init_keys:
    if k not in st.session_state:
        st.session_state[k] = None
st.session_state.drought_risk = 0.20
st.session_state.pest_risk = 0.20
st.session_state.has_run = False

# ===================== 侧边栏 =====================
with st.sidebar:
    st.markdown("# 🌾 项目简介")
    st.markdown("""
**小农户产量收益双目标可解释助农决策智能体**
面向四川山地丘陵小农户，解决农户种植中「产量与利润两难权衡」痛点。
- 数据源：盐亭生态站农学机理数据 + 四川省农业统计校验
- 技术链路：灾害情景仿真 → 成本‑收益核算 → 多目标帕累托权衡 → SHAP可解释演示 → 智能农事对策输出
> ⚠️ 仅为辅助决策工具，**不构成种植收益保证**
> SHAP为仿真可解释演示模块，非训练完成的真实模型
""")
    st.divider()
    st.markdown("### 💡项目创新点")
    st.markdown("""
1. 品种差异化仿真：常规/杂交稻、甜/糯玉米，切换品种自动加载农学参数
2. 双目标权衡：产量‑收益帕累托多套备选种植方案
3. 灾害情景一键仿真：干旱、虫害风险分开量化，提供田间参照辅助滑块选择
4. 可解释AI演示：SHAP因子贡献分析演示
5. 动态气象支持：内置静态气象，可选Open‑Meteo真实气象接口，网络异常自动降级
6. 落地导向：风险告警、通俗化农事指导、CSV报告导出
""")
    st.divider()
    st.markdown("### 📖使用说明")
    st.markdown("""
1. 选择作物与品种，也可开启自定义气象/自动气象
2. 对照田间实际情况，参考提示设置干旱、虫害风险
3. 填写每亩各项种植投入
4. 选择优化方向，点击【开始预测】
5. 查看测算、图表解读、农事建议，导出CSV报告
""")
    st.divider()
    demo_mode = st.checkbox("🎬答辩演示模式（一键填充示范参数）", value=False)
    if demo_mode:
        st.session_state.drought_risk = 0.20
        st.session_state.pest_risk = 0.20

# =====================主页面=====================
st.markdown("# 🌾 小农户产量收益双目标可解释助农决策智能体")
st.divider()
st.markdown("## 🌐 区位与灾害情景设置")
col_loc1, col_loc2, col_loc3 = st.columns(3)
with col_loc1:
    crop = st.selectbox("选择作物", list(crop_variety_list.keys()), index=0)
with col_loc2:
    breed = st.selectbox("选择品种", crop_variety_list[crop], index=0)
with col_loc3:
    use_custom_city = st.checkbox("自定义区域环境参数", value=False)

if st.session_state.crop_sel != crop or st.session_state.variety_sel != breed:
    vp = variety_param[crop][breed]
    st.session_state.base_yield = vp["default_yield"]
    st.session_state.sale_price = vp["default_price"]
    st.session_state.drought_coef = vp["drought_coef"]
    st.session_state.pest_coef = vp["pest_coef"]
    st.session_state.crop_sel = crop
    st.session_state.variety_sel = breed

env_info = None
if not use_custom_city:
    city = st.selectbox("选择四川城市", list(city_env.keys()), index=0)
    auto_meteo = st.checkbox("🌐自动获取该城市气象数据（Open‑Meteo，需要网络）", value=False)
    env_info = city_env[city].copy()
    if auto_meteo:
        lat = city_lat_lon[city]["lat"]
        lon = city_lat_lon[city]["lon"]
        try:
            url = (f"https://archive-api.open-meteo.com/v2/archive?latitude={lat}&longitude={lon}"
                   f"&start_date=2024-01-01&end_date=2024-12-31"
                   f"&daily=precipitation_sum,temperature_2m_mean&timezone=auto")
            resp = requests.get(url, timeout=8)
            resp.raise_for_status()
            data = resp.json()
            daily = data["daily"]
            precip_list = daily["precipitation_sum"]
            temp_list = daily["temperature_2m_mean"]
            total_precip = sum(x for x in precip_list if x is not None)
            act_temp = sum(t for t in temp_list if (t is not None and t > 10))
            total_precip = np.clip(total_precip, 500, 1800)
            act_temp = np.clip(act_temp, 2000, 4500)
            env_info["precip"] = round(total_precip)
            env_info["temp_sum"] = round(act_temp)
            st.success(f"✅已自动获取气象：降水 {env_info['precip']} mm，积温 {env_info['temp_sum']} ℃")
        except Exception as e:
            st.warning(f"⚠️自动气象获取失败，已回退本地内置气象。详情：{str(e)[:80]}")
            env_info = city_env[city].copy()
    st.info(f"📍 当前地区：**{city}**｜基准降水 {env_info['precip']} mm｜基准积温 {env_info['temp_sum']} ℃")
else:
    st.warning("⚠️ 开启自定义，手动输入区域气象参数")
    c_precip = st.number_input("年基准降水(mm)", min_value=500, max_value=1800, value=950)
    c_temp_sum = st.number_input("年活动积温(℃)", min_value=2000, max_value=4500, value=3400)
    env_info = {"precip": c_precip, "temp_sum": c_temp_sum}
    st.info(f"📍 当前【自定义区域】｜基准降水 {env_info['precip']} mm｜基准积温 {env_info['temp_sum']} ℃")

# 灾害情景预设按钮
st.markdown("## ⚡ 快速灾害情景预设")
col_btn1, col_btn2, col_btn3 = st.columns(3)
with col_btn1:
    btn_normal = st.button("✅ 正常年景")
with col_btn2:
    btn_dry = st.button("☀️ 偏干旱年份")
with col_btn3:
    btn_pest = st.button("🐛 虫害高发年")

if btn_normal:
    st.session_state.drought_risk = 0.20
    st.session_state.pest_risk = 0.20
elif btn_dry:
    st.session_state.drought_risk = 0.75
    st.session_state.pest_risk = 0.25
elif btn_pest:
    st.session_state.drought_risk = 0.20
    st.session_state.pest_risk = 0.80

col_ref1, col_ref2 = st.columns(2)
with col_ref1:
    st.markdown("#### 💡干旱风险参照（对照田间）")
    st.markdown("""
- **无旱：0.0～0.3**：土壤湿润，作物舒展，中午叶片不打卷
- **轻度干旱：0.3～0.6**：表层土偏干，正午叶片萎蔫，傍晚可以恢复
- **重度干旱：0.6～1.0**：土地开裂、植株明显缺水，胁迫很强
""")
with col_ref2:
    st.markdown("#### 💡虫害风险参照（对照田间）")
    st.markdown("""
- **虫害低发：0.0～0.3**：虫量很少，叶片基本完好
- **虫害中等发生：0.3～0.6**：发现害虫、少量叶片被啃食
- **虫害大爆发：0.6～1.0**：虫口密度高，大面积叶片受损
""")

drought_risk = st.slider("干旱风险", 0.0, 1.0, st.session_state.drought_risk, 0.01)
pest_risk = st.slider("虫害风险", 0.0, 1.0, st.session_state.pest_risk, 0.01)
st.session_state.drought_risk = drought_risk
st.session_state.pest_risk = pest_risk

def get_drought_level(val):
    if val <= 0.3:
        return "无旱"
    elif val <= 0.6:
        return "轻度干旱"
    else:
        return "重度干旱"

def get_pest_level(val):
    if val <= 0.3:
        return "虫害低发"
    elif val <= 0.6:
        return "虫害中等发生"
    else:
        return "虫害大爆发"

current_risk_score = drought_risk + pest_risk
curr_drought_lv = get_drought_level(drought_risk)
curr_pest_lv = get_pest_level(pest_risk)
st.info(f"🔍 当前状态：干旱风险={drought_risk:.2f}（{curr_drought_lv}）｜虫害风险={pest_risk:.2f}（{curr_pest_lv}）｜综合风险得分：{current_risk_score:.2f}")

# 每亩种植投入
st.markdown("## 📋 每亩种植投入设置")
col_cost1, col_cost2, col_cost3, col_cost4 = st.columns(4)
with col_cost1:
    seed_cost = st.number_input("种子成本(元)", min_value=0, value=80, step=1)
with col_cost2:
    fert_cost = st.number_input("肥料成本(元)", min_value=0, value=100, step=1)
with col_cost3:
    pesticide_cost = st.number_input("农药成本(元)", min_value=0, value=20, step=1)
with col_cost4:
    labor_cost = st.number_input("人工成本(元)", min_value=0, value=300, step=1)

col_ext1, col_ext2 = st.columns(2)
with col_ext1:
    base_yield = st.number_input("无灾害基础亩产(kg)", min_value=0, value=st.session_state.base_yield, step=1)
with col_ext2:
    sale_price = st.number_input("农产品售价(元/kg)", min_value=0.01, value=st.session_state.sale_price, step=0.01)

st.markdown("## 🎯 双目标方案模式选择")
opt_mode = st.radio("选择优化方向",
                    ["优先高产", "均衡方案（推荐大多数农户）", "优先高利润"],
                    index=1)
run_btn = st.button("🚀 开始预测", type="primary")

if run_btn:
    st.session_state.has_run = False
    drought_coef = st.session_state.drought_coef
    pest_coef = st.session_state.pest_coef
    err_msg = None
    if base_yield <= 0:
        err_msg = "❌无灾害基础亩产必须大于0，请重新输入！"
    elif sale_price <= 0:
        err_msg = "❌农产品售价必须大于0！"
    elif (seed_cost < 0 or fert_cost < 0 or pesticide_cost < 0 or labor_cost < 0):
        err_msg = "❌各项成本不能为负数！"
    if err_msg is not None:
        st.error(err_msg)
    else:
        reduce_rate = drought_risk * drought_coef + pest_risk * pest_coef
        reduce_rate = np.clip(reduce_rate, 0.0, 0.85)
        disaster_yield = base_yield * (1 - reduce_rate)
        income = disaster_yield * sale_price
        total_cost = seed_cost + fert_cost + pesticide_cost + labor_cost
        profit = income - total_cost

        SCALE_COST_HIGH_YIELD = 1.08
        SCALE_YIELD_HIGH_YIELD = 1.05
        SCALE_COST_BALANCED = 1.00
        SCALE_YIELD_BALANCED = 1.00
        SCALE_COST_HIGH_PROFIT = 0.82
        SCALE_YIELD_HIGH_PROFIT = 0.97

        cost_high_yield = total_cost * SCALE_COST_HIGH_YIELD
        cost_balanced = total_cost * SCALE_COST_BALANCED
        cost_high_profit = total_cost * SCALE_COST_HIGH_PROFIT

        yield_high_yield = disaster_yield * SCALE_YIELD_HIGH_YIELD
        yield_balanced = disaster_yield * SCALE_YIELD_BALANCED
        yield_high_profit = disaster_yield * SCALE_YIELD_HIGH_PROFIT

        scheme_data = pd.DataFrame([
            {
                "方案": "优先高产",
                "亩产(kg)": round(yield_high_yield, 1),
                "净利润(元)": round(yield_high_yield * sale_price - cost_high_yield, 1),
                "适配农户": "水肥条件充足、防灾条件较好，优先保障产量"
            },
            {
                "方案": "均衡方案",
                "亩产(kg)": round(yield_balanced, 1),
                "净利润(元)": round(yield_balanced * sale_price - cost_balanced, 1),
                "适配农户": "大多数普通农户首选，兼顾产量和收益平衡"
            },
            {
                "方案": "优先高利润",
                "亩产(kg)": round(yield_high_profit, 1),
                "净利润(元)": round(yield_high_profit * sale_price - cost_high_profit, 1),
                "适配农户": "投入预算有限、地块少，精简农资，优先拉高利润"
            }
        ])

        shap_temp = np.clip(env_info["temp_sum"] / 70, 10, 200)
        shap_precip = np.clip(env_info["precip"] / 6, 10, 220)
        shap_drought = drought_risk * 210
        shap_pest = pest_risk * 250
        shap_name = ["Accumulated Temp", "Precipitation", "Drought Risk", "Pest Risk"]
        shap_val = [shap_temp, shap_precip, shap_drought, shap_pest]

        rice_base_y = 450
        rice_price = 2.60
        rice_dmg = 1 - (drought_risk * 0.32 + pest_risk * 0.42)
        rice_profit = (rice_base_y * rice_dmg) * rice_price - total_cost

        corn_base_y = 520
        corn_price = 1.80
        corn_dmg = 1 - (drought_risk * 0.38 + pest_risk * 0.35)
        corn_profit = (corn_base_y * corn_dmg) * corn_price - total_cost

        risk_score = drought_risk + pest_risk
        drought_dominant = drought_risk > pest_risk
        if risk_score < 0.4:
            risk_level = "低风险"
            farm_advice = "✅ 当前没有明显干旱、虫害威胁，地里墒情比较稳，照着平常的办法管护，定期巡田观察长势就可以。"
        elif risk_score < 1.0:
            risk_level = "中风险"
            if drought_dominant:
                farm_advice = "⚠️ 干旱胁迫占主导，建议提前备好灌溉条件，维持土壤墒情，降低减产风险。"
            else:
                farm_advice = "⚠️ 虫害风险更高，要增加田间巡查频次，提前备好药剂，抓住虫害早期防控窗口。"
        else:
            risk_level = "高风险"
            farm_advice = "🔴 灾害综合风险偏高，谨慎追加农资投入，可以考虑调整种植安排，控制潜在亏损。"

        res_table = pd.DataFrame([
            {"项目": "基础亩产(kg)", "数值": base_yield},
            {"项目": "灾害后实际亩产(kg)", "数值": round(disaster_yield, 1)},
            {"项目": "销售收入(元)", "数值": round(income, 1)},
            {"项目": "总成本(元)", "数值": total_cost},
            {"项目": "净利润(元)", "数值": round(profit, 1)},
        ])

        st.session_state.has_run = True
        st.session_state.res_table = res_table
        st.session_state.scheme_data = scheme_data
        st.session_state.farm_advice = farm_advice
        st.session_state.risk_level = risk_level

        st.markdown("## 📊 测算结果总表")
        st.dataframe(res_table, use_container_width=True)
        if profit < 0:
            st.error(f"⚠️ 告警：当前情景测算净利润为负：{round(profit,1)}元，该种植情景存在亏损风险！")
        else:
            st.success(f"💡 当前风险等级：{risk_level}｜农事建议：{farm_advice}")

        st.markdown("## 📋 产量‑收益三套权衡备选方案")
        st.dataframe(scheme_data, use_container_width=True)

        buf_csv = StringIO()
        combined_df = pd.concat([res_table, pd.DataFrame([{}]), scheme_data], axis=0)
        combined_df.to_csv(buf_csv, index=False, encoding="utf-8-sig")
        st.download_button("📥 导出完整测算报告CSV", buf_csv.getvalue(),
                           file_name="助农完整测算报告.csv", mime="text/csv")

        # 图1 成本构成
        st.markdown("## 📈 图1：成本构成图（Cost Composition）")
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        cost_names = ["Seed", "Fertilizer", "Pesticide", "Labor"]
        cost_vals = [seed_cost, fert_cost, pesticide_cost, labor_cost]
        ax1.bar(cost_names, cost_vals, color="#4472C4")
        ax1.set_ylabel("Cost (Yuan / Mu)")
        ax1.set_title("Per-Mu Cost Breakdown")
        st.pyplot(fig1)
        plt.close(fig1)

        max_cost_val = max(cost_vals)
        max_name = cost_names[cost_vals.index(max_cost_val)]
        sum_c = sum(cost_vals)
        pct = max_cost_val / sum_c * 100
        interp1 = f"📝图表解读：当前投入中 {max_name} 开支最高，占总成本 {pct:.1f}%。如果想压缩成本，可以优先评估这项投入的投入产出效率，在不明显影响产量的前提下适度优化。"
        st.info(interp1)

        # 图2 SHAP模拟
        st.markdown("## 📈 图2：SHAP因子影响分析（模拟演示）")
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.barh(shap_name, shap_val, color="#5B9BD5")
        ax2.set_xlabel("SHAP Weight (Simulated)")
        ax2.set_title("Feature Contribution Simulation")
        ax2.invert_yaxis()
        st.pyplot(fig2)
        plt.close(fig2)

        max_shap_val = max(shap_val)
        max_shap_name = shap_name[shap_val.index(max_shap_val)]
        interp2 = f"📝图表解读：仿真结果显示，{max_shap_name} 对收益的扰动贡献最大。在田间管理中，优先管控这个因素，对稳定产量收益的效果会更明显；本图仅为可解释演示，不是模型真实输出。"
        st.info(interp2)

        # 图3 作物收益对比，固定 -600 ~ 600
        st.markdown("## 📈 图3：同环境水稻‑玉米收益对比")
        fig3, ax3 = plt.subplots(figsize=(8, 4))
        crop_n = ["Rice", "Corn"]
        crop_p = [np.clip(rice_profit, -600, 600), np.clip(corn_profit, -600, 600)]
        bar_color = ["#4472C4", "#ED7D31"]
        ax3.bar(crop_n, crop_p, color=bar_color)
        ax3.set_ylim(-600, 600)
        ax3.axhline(y=0, linestyle="--", c="red", lw=2, label="Break-even Line")
        ax3.set_ylabel("Profit (Yuan / Mu)")
        ax3.set_title("Profit Comparison under Same Risk Scenario")
        ax3.legend()
        st.pyplot(fig3)
        plt.close(fig3)

        if rice_profit > corn_profit:
            interp3 = f"📝图表解读：当前风险条件下，水稻每亩净收益{rice_profit:.1f}元，高于玉米的{corn_profit:.1f}元。从收益维度看优先选水稻更合适；风险变化后两者收益差也会跟着变动。"
        elif corn_profit > rice_profit:
            interp3 = f"📝图表解读：当前风险条件下，玉米每亩净收益{corn_profit:.1f}元，高于水稻的{rice_profit:.1f}元。这套灾害情景下玉米的经济效益更占优势。"
        else:
            interp3 = f"📝图表解读：当前情景水稻、玉米收益比较接近，水稻{rice_profit:.1f}元、玉米{corn_profit:.1f}元，可以结合你更擅长管护的品种来定。"
        if rice_profit < 0 and corn_profit < 0:
            interp3 += " 两个品种都落在亏损区间，建议谨慎安排种植，考虑调整投入或者换作物。"
        st.info(interp3)

        # 图4 产量‑收益双目标权衡图
        st.markdown("## 📈 图4：产量‑收益双目标权衡图")
        fig4, ax4 = plt.subplots(figsize=(8, 4.5))
        colors = ["#4472C4", "#7030A0", "#ED7D31"]
        labels = ["High Yield Priority", "Balanced Plan", "High Profit Priority"]
        xs = list(scheme_data["亩产(kg)"])
        ys = [np.clip(v, -2000, 5000) for v in scheme_data["净利润(元)"]]
        for idx, (x, y, lab, c) in enumerate(zip(xs, ys, labels, colors)):
            ax4.scatter(x, y, color=c, s=90, zorder=6, label=lab)
        ax4.axhline(y=0, linestyle="--", c="red", lw=2, label="Break-even Line")
        ax4.set_xlabel("Yield (kg / Mu)")
        ax4.set_ylabel("Profit (Yuan / Mu)")
        ax4.set_title("Yield‑Profit Multi‑objective Trade‑off")
        ax4.legend()
        st.pyplot(fig4)
        plt.close(fig4)

        y_max = max(ys)
        best_idx = ys.index(max(ys))
        best_name = labels[best_idx]
        interp4 = f"📝图表解读：三套方案里「{best_name}」净利润最高，达到{y_max:.1f}元。高产方案往往配套更高的农资投入，不一定利润最高，农户可以结合自己的资金和土地条件取舍。"
        if any(v < 0 for v in ys):
            interp4 += " 提醒：部分方案落到盈亏线下方，代表会亏损，选择时尽量避开。"
        st.info(interp4)

        st.divider()
        st.markdown("## 📜 农事调控指导")
        st.success(farm_advice)
