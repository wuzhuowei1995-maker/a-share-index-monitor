# 融资增量网格独立配置文件
# 字段说明:
# (etf_code, etf_name, etf_prefix, index_code, index_name, index_kind,
#  default_step_pct, down_buffer_pct, fuse_pct, margin_apr, fee_rate, default_credit)
#
# index_kind 可选: "PURE_CSI"(中证官网+东财), "SH_CSI"(腾讯sh), "SZ_CSI"(腾讯sz), "CNI"(国证)

MARGIN_GRID_CONFIG = [
    (
        "512890", "红利低波ETF", "sh",
        "H30269", "中证红利低波", "PURE_CSI",
        2.0,    # 推荐默认步长 (%)，页面内支持实时切换 1.5% / 2.0% / 2.5%
        16.0,   # 默认向下兜底缓冲幅度 (%) -> 2.0% 步长对应 8 格
        80.0,   # 高位熔断红线 (%)：底层指数 bias250 分位 > 80% 禁止新开融资买单
        4.5,    # 融资年化利率 (%)
        0.0001, # 单边佣金率（万一免五）
        80000,  # 页面默认演示授信总额（元），可在网页上随时修改并自动记忆
    ),

    # ===== 未来新增标的时，取消注释或按此格式追加即可 =====
    # (
    #     "512800", "银行ETF", "sh",
    #     "399986", "中证银行", "SZ_CSI",
    #     2.0, 16.0, 80.0, 4.5, 0.0001, 80000,
    # ),
]
