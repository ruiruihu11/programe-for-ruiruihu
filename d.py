import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.optimize import linear_sum_assignment

# ===================== 全局基础配置 =====================
st.set_page_config(page_title="学生碳足迹认知聚类分析系统", layout="wide")
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 系统账号配置（可自行增删） =====================
# 管理员账号
ADMIN_ACCOUNT = {"username": "admin", "pwd": "123456"}
# 学生编号池（模拟学生学号，可替换为真实学号）
STUDENT_ID_LIST = [f"S{str(i).zfill(3)}" for i in range(1, 201)]

# 初始化会话状态（保存登录状态、身份、当前用户）
if "login_status" not in st.session_state:
    st.session_state.login_status = False
    st.session_state.user_role = None  # admin / student
    st.session_state.user_id = None

# ===================== 2. 数据加载与预处理（全局缓存） =====================
@st.cache_data
def load_and_preprocess():
    # 读取数据
    df = pd.read_csv(r"D:\人工智能\student-responses-without-ids.csv")
    # 模拟添加学生编号（和STUDENT_ID_LIST一一对应）
    df["学生编号"] = STUDENT_ID_LIST[:len(df)]

    # 数值特征处理
    df_num = df.select_dtypes(include=['int64', 'float64'])
    if 'Timestamp' in df_num.columns:
        df_num = df_num.drop(['Timestamp'], axis=1)
    X_raw = df_num.values

    # 标准化 + PCA降维
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    pca = PCA(n_components=2, random_state=42)
    X_pca_2d = pca.fit_transform(X_scaled)

    # 聚类模型训练
    best_k = 4
    # K-Means
    kmeans = KMeans(n_clusters=best_k, init='k-means++', random_state=42, n_init=50)
    k_label = kmeans.fit_predict(X_scaled)
    score_km = silhouette_score(X_scaled, k_label)

    # 层次聚类 + 标签对齐
    agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
    agg_label = agg.fit_predict(X_scaled)

    def align_labels(true, pred, n_cluster):
        w = np.zeros((n_cluster, n_cluster))
        for i in range(n_cluster):
            for j in range(n_cluster):
                w[i, j] = np.sum((pred == i) & (true == j))
        row_ind, col_ind = linear_sum_assignment(-w)
        new_label = np.zeros_like(pred)
        for i, j in zip(row_ind, col_ind):
            new_label[pred == i] = j
        return new_label

    agg_label_aligned = align_labels(k_label, agg_label, best_k)
    score_agg = silhouette_score(X_scaled, agg_label_aligned)

    # DBSCAN 异常检测
    db = DBSCAN(eps=1.8, min_samples=5)
    db_label = db.fit_predict(X_scaled)
    db_plot_label = np.where(db_label == -1, -1, 0)

    # 类别名称映射
    cluster_names = {
        0: "自律稳定型",
        1: "学习焦虑型",
        2: "行为积极型",
        3: "适应困难型"
    }
    df["学生类型"] = [cluster_names[label] for label in k_label]
    df["是否异常"] = ["异常学生" if x == -1 else "正常学生" for x in db_plot_label]

    # 统计数据
    total_count = len(df)
    normal_count = (db_plot_label == 0).sum()
    outlier_count = (db_plot_label == -1).sum()
    type_count = df["学生类型"].value_counts()

    return (df, X_scaled, X_pca_2d, k_label, agg_label_aligned, db_plot_label,
            score_km, score_agg, total_count, normal_count, outlier_count, type_count, cluster_names)

# 加载所有数据与模型结果
df, X, X_pca, k_label, agg_label_aligned, db_plot_label, \
score_km, score_agg, total_count, normal_count, outlier_count, type_count, cluster_names = load_and_preprocess()

# 配色
color_list = ['#2ca02c', '#ffdd00', '#1f77b4', '#d62728']
four_cmap = ListedColormap(color_list)

# ===================== 3. 登录页面（未登录状态） =====================
if not st.session_state.login_status:
    st.title("🎓 学生碳足迹认知聚类分析系统")
    st.markdown("---")
    st.subheader("🔐 用户登录")

    # 分栏：管理员登录 / 学生登录
    col_login1, col_login2 = st.columns(2)

    with col_login1:
        st.info("👨‍💻 管理员登录（查看全量数据、分析报表）")
        admin_user = st.text_input("管理员账号", key="admin_user")
        admin_pwd = st.text_input("管理员密码", type="password", key="admin_pwd")
        if st.button("管理员登录", type="primary"):
            if admin_user == ADMIN_ACCOUNT["username"] and admin_pwd == ADMIN_ACCOUNT["pwd"]:
                st.session_state.login_status = True
                st.session_state.user_role = "admin"
                st.rerun()
            else:
                st.error("账号或密码错误！")

    with col_login2:
        st.info("👩‍🎓 学生登录（仅查看个人分类与建议）")
        stu_id = st.text_input("请输入你的学生编号（例：S001）", key="stu_id")
        if st.button("学生登录", type="primary"):
            if stu_id in STUDENT_ID_LIST and stu_id in df["学生编号"].values:
                st.session_state.login_status = True
                st.session_state.user_role = "student"
                st.session_state.user_id = stu_id
                st.rerun()
            else:
                st.error("学生编号不存在，请检查！")

    st.markdown("---")
    st.caption("默认管理员账号：admin  密码：123456 | 学生编号范围：S001 ~ S086")
    st.stop()

# ===================== 4. 通用顶部栏（已登录） =====================
st.title("🎓 学生碳足迹认知聚类分析系统")
role_text = "管理员" if st.session_state.user_role == "admin" else "学生"
st.success(f"当前登录身份：{role_text}")

# 退出登录按钮
if st.button("🚪 退出登录"):
    st.session_state.login_status = False
    st.session_state.user_role = None
    st.session_state.user_id = None
    st.rerun()

st.markdown("""
**系统说明**
- 采用算法：K 均值聚类、层次聚类、DBSCAN 异常检测
- 聚类规则：固定分为 4 类学生
""")
st.divider()

# ===================== 5. 学生端页面（权限：仅个人信息+碳足迹测算） =====================
if st.session_state.user_role == "student":
    stu_id = st.session_state.user_id
    # 筛选当前学生个人数据
    personal_data = df[df["学生编号"] == stu_id].iloc[0]
    stu_type = personal_data["学生类型"]
    is_abnormal = personal_data["是否异常"]

    st.subheader("📋 你的个人分析报告")
    st.write(f"**学生编号：** {stu_id}")
    st.write(f"**你的认知类型：** :blue[{stu_type}]")
    st.write(f"**状态判定：** {'🔴 异常样本' if is_abnormal == '异常学生' else '🟢 正常学生'}")
    st.divider()

    # 个性化建议方案
    st.subheader("💡 专属低碳行动建议")
    advice_dict = {
        "自律稳定型": """
        ✅ 【自律稳定型】你拥有良好的低碳认知与行为习惯！
        1. 可以主动担任班级低碳宣传员，带动身边同学一起践行低碳；
        2. 学习简易碳核算知识，尝试统计宿舍、班级的碳足迹；
        3. 积极参与校园环保志愿、碳中和相关实践活动。
        """,
        "学习焦虑型": """
        ⚠️ 【学习焦虑型】你十分关注环境问题，但容易产生焦虑情绪，行动偏少。
        1. 减少负面气候资讯浏览，不必过度担忧；
        2. 从微小行动做起：随手关灯、节约粮食、减少浪费；
        3. 多参与线下低碳实践，用实际行动缓解焦虑感。
        """,
        "行为积极型": """
        🚀 【行为积极型】你乐于践行低碳行为，可塑性极强！
        1. 坚持日常低碳习惯，参与校园低碳打卡、环保竞赛；
        2. 拓展学习碳经济、碳减排等相关知识；
        3. 尝试记录个人每日碳足迹，持续优化生活方式。
        """,
        "适应困难型": """
        📚 【适应困难型】目前低碳认知相对薄弱，建议从零开始学习。
        1. 多看趣味环保科普内容，先了解基础碳足迹知识；
        2. 从节约水电、减少一次性用品等小事开始改变；
        3. 积极参加班级环保活动，逐步培养低碳意识。
        """
    }
    st.info(advice_dict[stu_type])
    st.divider()

    # 学生专属：个人碳足迹测算工具
    st.subheader("🧮 个人每日碳足迹测算工具")
    st.markdown("根据你的日常行为，估算每日碳排放量（单位：kg CO₂）")
    col_a, col_b, col_c = st.columns(3)
    transport = col_a.selectbox("通勤方式", ["步行/骑行", "公交/地铁", "私家车"])
    electric = col_b.slider("每日用电时长(小时)", 0, 12, 4)
    disposable = col_c.radio("是否常用一次性用品", ["否", "是"])

    trans_coef = {"步行/骑行": 0, "公交/地铁": 0.2, "私家车": 1.8}
    elec_coef = 0.15
    disp_coef = 0.3 if disposable == "是" else 0

    total_carbon = trans_coef[transport] + electric * elec_coef + disp_coef
    st.metric("📌 估算每日碳排放量", f"{total_carbon:.2f} kg CO₂")

    if total_carbon < 0.8:
        st.success("✅ 低碳生活达人，继续保持！")
    elif total_carbon < 1.5:
        st.warning("⚠️ 碳排放中等，可以适当优化日常行为")
    else:
        st.error("❌ 碳排放偏高，建议减少私家车与一次性用品使用")

    st.divider()
    st.caption("本工具仅供参考，助力你养成低碳生活习惯")
    st.stop()

# ===================== 6. 管理员端页面（全功能，已移除干预模拟板块） =====================
if st.session_state.user_role == "admin":
    # 6.1 数据总览
    st.subheader("📊 全局数据总览")
    col1, col2, col3 = st.columns(3)
    col1.metric("总人数", total_count)
    col2.metric("正常学生人数", normal_count)
    col3.metric("异常学生人数", outlier_count)
    st.divider()

    # 6.2 三张聚类可视化图 + 配色交互
    st.subheader("📈 聚类可视化图表")
    color_mode = st.radio("图表配色选择", ["默认配色", "冷色调", "暖色调"], horizontal=True)
    if color_mode == "冷色调":
        cmap_use = ListedColormap(['#1f77b4', '#9467bd', '#8c564b', '#17becf'])
    elif color_mode == "暖色调":
        cmap_use = ListedColormap(['#ff7f0e', '#d62728', '#2ca02c', '#ffbb78'])
    else:
        cmap_use = four_cmap

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    # K均值
    ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=k_label, cmap=cmap_use, s=50)
    ax1.set_title(f"K 均值聚类（4类）\n轮廓系数: {score_km:.2f}")
    # DBSCAN
    mask = db_plot_label != -1
    ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], c='#2ca02c', s=50, label="正常学生")
    ax2.scatter(X_pca[~mask, 0], X_pca[~mask, 1], c='red', s=70, label="异常学生")
    ax2.set_title("DBSCAN 异常检测")
    ax2.legend()
    # 层次聚类
    ax3.scatter(X_pca[:, 0], X_pca[:, 1], c=agg_label_aligned, cmap=cmap_use, s=50)
    ax3.set_title(f"层次聚类（对齐后4类）\n轮廓系数: {score_agg:.2f}")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.divider()

    # 6.3 四类学生人数统计
    st.subheader("👥 四类学生人数统计")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("自律稳定型", type_count.get("自律稳定型", 0))
    c2.metric("学习焦虑型", type_count.get("学习焦虑型", 0))
    c3.metric("行为积极型", type_count.get("行为积极型", 0))
    c4.metric("适应困难型", type_count.get("适应困难型", 0))
    st.divider()

    # 6.4 群体特征交互式分析
    st.subheader("🔎 群体特征深度分析")
    select_group = st.selectbox("选择分析群体", list(cluster_names.values()))
    group_df = df[df["学生类型"] == select_group]
    group_num_df = group_df.select_dtypes(include=['int64','float64'])
    st.write(f"### {select_group} 样本数量：{len(group_df)} 人")
    st.dataframe(group_num_df.describe(), use_container_width=True)

    st.write("#### 该群体指标均值柱状图")
    mean_series = group_num_df.mean()
    fig2, ax = plt.subplots(figsize=(12, 4))
    mean_series.plot(kind="bar", ax=ax, color="#1f77b4")
    ax.set_title(f"{select_group} 认知&行为指标均值")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)
    st.divider()

    # 6.5 按类型筛选查看全体学生数据
    st.subheader("🔍 按类型查看全体学生数据")
    select_opt = st.selectbox(
        "请选择查看类别",
        ["全部学生", "自律稳定型", "学习焦虑型", "行为积极型", "适应困难型", "异常学生"]
    )
    if select_opt == "全部学生":
        show_data = df
    elif select_opt == "异常学生":
        show_data = df[df["是否异常"] == "异常学生"]
    else:
        show_data = df[df["学生类型"] == select_opt]
    st.dataframe(show_data, use_container_width=True)
    st.divider()

    # 6.6 算法评价 + 数据导出
    st.subheader("📋 算法评价与结果导出")
    eval_table = pd.DataFrame({
        "算法名称": ["K 均值聚类", "层次聚类", "DBSCAN 异常检测"],
        "聚类数量": [4, 4, "二分类（正常/异常）"],
        "轮廓系数": [round(score_km, 3), round(score_agg, 3), "不适用"]
    })
    st.table(eval_table)

    csv_data = df.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        label="📥 一键下载全中文结果表格",
        data=csv_data,
        file_name="学生碳足迹聚类分析结果.csv",
        mime="text/csv"
    )