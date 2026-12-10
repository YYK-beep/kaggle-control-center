# kctl — 极简本地 Kaggle 多账号中控 CLI

专为 **AI Agent 与自动化脚本** 设计的超轻量级本地 Kaggle 多账号控制中心：
- **零额外依赖**：仅依赖 Python 标准库（SQLite）+ 官方 `kaggle` CLI。
- **零全局污染**：每次调用使用临时隔离环境变量（`KAGGLE_USERNAME`/`KAGGLE_KEY`/`KAGGLE_CONFIG_DIR`），不修改 `~/.kaggle/kaggle.json`，支持多账号并发安全调用。
- **无常驻进程 / 无后台轮询**：全部命令均为单次同步调用；每次 `kernel status` 在检测到任务完成时自动估算并扣减该账号 GPU 额度，同时支持手动校准。
- **Agent 原生 `--json` 输出**：所有命令均支持 `--json`，统一返回 `{"ok": true, "data": ...}` 或 `{"ok": false, "error": ...}`。

## 安装

```powershell
pip install --no-build-isolation --no-deps -e .
```

本地状态默认存放在 `~/.kctl/state.db`（可通过环境变量 `KCTL_HOME` 自定义路径）。

## 快速上手

### 1. 添加并验证账号
```powershell
# 使用新版 Kaggle API Token（自动识别用户名）
kctl account add acc1 --token KGAT_xxx --tag gpu

# 从 kaggle.json 导入
kctl account add acc2 --from-json D:\keys\acc2\kaggle.json --tag gpu

# 或直接传入用户名和 Key
kctl account add acc3 -u myuser3 -k <api_key> --gpu-limit 30 --gpu-used 5 --tag gpu

# 验证凭证是否有效
kctl account test acc1

# 查看所有账号与总 GPU 额度
kctl status
```

### 2. GPU 额度管理与智能选号
```powershell
# 自动挑选当前负载最低、剩余 GPU 额度最多的账号
kctl account pick --min-gpu 2 --tag gpu --json

# 手动校准某账号剩余额度
kctl quota set acc1 --remaining 18.5

# 每周重置所有账号额度
kctl quota reset --all
```

### 3. 数据集上传、拉取与跨账号同步
```powershell
# 自动识别新建(create)或更新版本(version)
kctl dataset push .\data_folder -a acc1 --slug my-dataset -m "v1"

# 聚合查看所有启用账号的数据集
kctl dataset list

# 跨账号同步数据集
kctl dataset sync user1/my-dataset --from acc1 --to acc2
```

### 4. Notebook / 脚本推送、单次查状态与拉取产出
```powershell
# 自动挑选 GPU 最充裕的账号并提交单个脚本或目录
kctl kernel run .\train.py --gpu --dataset user2/my-dataset --accelerator NvidiaTeslaT4 --json

# 单次查询状态（无轮询；任务完成时自动扣减 GPU 额度）
kctl kernel status r_1a2b3c4d --json

# 下载运行结果与日志
kctl kernel output r_1a2b3c4d -o .\outputs\run1
```

更多面向 AI Agent 的调用规范请查看 [AGENT_GUIDE.md](./AGENT_GUIDE.md)。
