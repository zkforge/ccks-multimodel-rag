# Issues 依赖关系

这些 issue 按垂直切片组织。每个 issue 都必须先写测试并确认失败，再实现，再跑测试确认通过。

## 推荐顺序

```text
00-project-scaffold
  └── 01-pipeline-contract-runner

00-project-scaffold
  └── 02-mineru-cli-batch
      └── 03-page-evidence-rendering
          ├── 04-visual-page-qa
          └── 05-dense-milvus-retrieval
              └── 06-bm25-sparse-hybrid
                  ├── 07-text-qa-rerank-generation
                  └── 08-page-qa-retrieval-supplement

04 + 07 + 08
  └── 10-real-smoke-e2e
      └── 11-validation-run
          └── 12-test-submission-safeguards

01-pipeline-contract-runner
  └── 09-evaluation-metrics-and-split
      └── 10-real-smoke-e2e
```

## 可并行项

- Issue 01 和 Issue 02 可在 Issue 00 后并行。
- Issue 04 和 Issue 05 可在 Issue 03 后并行。
- Issue 07 和 Issue 08 可在 Issue 06 后并行，但 Issue 08 还依赖 Issue 04 的图题链路。
- Issue 09 可在 Issue 01 后提前做，因为它只需要预测/答案文件合同，不需要真实 vLLM。

## 命名约定

- `Pipeline Contract Runner`：使用 fake/stub 后端，只验证 pipeline 合同，不是真实 smoke。
- `Real Smoke E2E`：使用真实 MinerU 输出、页图、hybrid 检索和 vLLM。
- `predictions.jsonl`：运行产物。
- `submission.jsonl`：最终提交文件，由 predictions 导出和校验。
- 默认配置在 Issue 05 之前保持 `retrieval.backend: dense`。Issue 06 完成后，真实 smoke、val 和 test 运行必须显式使用 `--mode hybrid` 或等价配置覆盖。
