# 图像间混合相似度实验

混合模式在线性融合原始余弦相似度和上下文重加权相似度后，再用融合分数选择图像间 Top-8 邻居并构造图。参数 `--context-reweight-mix` 表示上下文重加权相似度占比，取 0、0.5、1 分别对应纯余弦、等权混合和完整重加权。默认使用完整重加权。

## 实验设置

三组使用同一张 RTX 3090、PyTorch 2.6.0+cu124、同一批官方 RN50 预提取特征和固定样本顺序。两套数据均为 Zero-shot，使用已修复的增量 KNN、原版历史伪标签更新和相同传播参数。每组运行一次。

## 结果

| 数据集 | 纯余弦 | 50/50 混合 | 完整重加权 | 混合相对完整重加权 | 改对 / 改错 |
|---|---:|---:|---:|---:|---:|
| DTD（1,692 张） | 53.78% | 54.08% | 54.67% | −0.59 个百分点 | 13 / 23 |
| EuroSAT（8,100 张） | 49.44% | 49.70% | 50.01% | −0.31 个百分点 | 189 / 214 |

两套数据上的 50/50 混合都位于两个端点之间，完整重加权在本次三组对照中取得最高准确率。相对完整重加权，混合模式改变了 DTD 的 1,349 张和 EuroSAT 的 7,951 张图像的历史近邻集合。融合分数同时决定近邻和边权，两者在这轮实验中共同变化。

DTD 索引 146 的样本由 interlaced 改判为真实类别 zigzagged，历史近邻中索引 48 被索引 27 替换。索引 62 的样本则由正确的 studded 改错为 crystalline。完整计数、近邻重叠和单次运行耗时见 [实验 CSV](hybrid_similarity.csv)。

## 复现

在仓库根目录按 [运行说明](../docs/SETUP.md) 准备环境和特征，然后运行以下命令。使用已有特征目录时，传入相应的 `--features-path`。

```bash
for dataset in DTD eurosat; do
  for variant in raw hybrid reweighted; do
    python experiments/run_hybrid_similarity.py \
      --dataset "$dataset" --variant "$variant" --output-dir results/hybrid_run
  done
done
python -m unittest discover -s tests -p test_incremental_knn.py -v
```

实验脚本按组保存预测类别、真实类别、历史近邻索引、Top-1 准确率、耗时和特征 SHA-256。计时包含 ECALP 特征加载和逐样本观测。
