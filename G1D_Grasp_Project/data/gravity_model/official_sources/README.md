# 固定的厂家资料

2026-10-13 下载，用于离线核对 G1-D / RH56H1 负载。

- `g1_d.urdf`、`g1d_arm_example.cpp`：Unitree 官方固定 commit；来源和 SHA256
  在 `unitree_sources.json`，适用 BSD-3-Clause 原文见相应 LICENSE 文件。
- `product_cn.html`、`download_hands_cn.html`、`RH56H1-User-Manual-V1.2.pdf`：
  Inspire 官方完整快照，URL、SHA256、查到和未查到的参数在
  `rh56h1_evidence.json`。这些是厂家资料，不适用 Unitree 的代码许可证。
- 手册和产品页没有给出明确的 RH56H1 质心/惯量或 G1-D 装配变换。
  这里未收录未经型号核实的通用手 CAD。

原件不做参数修改。派生结果保存在相邻准备目录，输入配置为
`config/rh56h1_load_model.json`。
