# Study_ML

# Credit Card Fraud Detection

Projeto de machine learning para detecção de fraudes em transações de cartão de crédito, com foco em boas práticas de pré-processamento, tratamento de desbalanceamento de classes (~0,17% de fraudes) e avaliação de modelos.

---

## Como rodar

1. Baixe o [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) no Kaggle.
2. Instale as dependências e configure o caminho dos dados:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # ajuste CREDITCARD_DATA_PATH
```

3. Rode os experimentos:

```bash
python train.py                      # split estratificado 70/30
python train.py --temporal           # teste com as transações mais recentes
python train.py --drop-duplicates    # remove linhas repetidas
```

Cada execução sobrescreve os relatórios. Use `--output outra_pasta` para guardar os resultados separados.

---

## Experimentos

| Algoritmo | Sem balanceamento | Peso de classe | SMOTE |
|---|---|---|---|
| Logistic Regression | `LR` | `LR + peso` | `LR + SMOTE` |
| Random Forest | `RF` | `RF + peso` | `RF + SMOTE` |
| XGBoost | `XGB` | `XGB + peso 10`, `XGB + peso` (razão negativos/positivos) | `XGB + SMOTE` |

## Protocolo de avaliação

```
Carga → Amount_Log (remove Amount) → split treino/teste
→ no treino: CV estratificada 5-fold (scaler e SMOTE dentro do pipeline)
→ threshold de maior F1 nas previsões da CV
→ reajuste no treino completo → avaliação no teste
```

- O modelo é escolhido pela Average Precision da validação cruzada (`AP_cv`).
- O conjunto de teste não participa da escolha do threshold nem do modelo.
- Com `--temporal`, o teste é posterior ao treino, mas os folds da CV continuam aleatórios.

## Resultados

Gerados pelo `train.py` em `reports/`:

| Arquivo | Conteúdo |
|---|---|
| `metricas.csv` | AP, ROC AUC, precision, recall, F1 e threshold por modelo |
| `figures/curva_pr.png` | Curvas Precision-Recall de todos os modelos |
| `figures/matrizes_confusao.png` | Matrizes de confusão em contagens |
| `figures/threshold.png` | Precision, recall e F1 por threshold (melhor modelo) |
| `figures/importancia.png` | Variáveis mais importantes (melhor modelo) |

---

## Estrutura do projeto

```
.
├── src/
│   ├── config.py      # .env, caminhos e constantes
│   ├── data.py        # carga e split
│   ├── models.py      # pipelines
│   ├── evaluate.py    # CV, threshold e métricas
│   └── plots.py       # gráficos
├── train.py           # roda todos os experimentos
├── requirements.txt
├── .env.example
└── README.md
```

---

## Lições aprendidas

| Problema | Impacto | Solução |
|---|---|---|
| Scaler sem `fit`/`transform` separados | Data leakage | Scaler dentro do pipeline |
| SMOTE antes do split | Data leakage nas métricas | SMOTE dentro do pipeline do imblearn |
| `predict` em vez de `predict_proba` na curva PR | Curva degenerada | Usar `predict_proba(x)[:, 1]` |
| Threshold aplicado sobre `predict` | Threshold sem efeito | Aplicar sobre as probabilidades |
| Threshold escolhido no teste | Resultado otimista | Escolher pela CV no treino |
| `Amount` junto de `Amount_Log` | Variável redundante | Remover `Amount` |

---

## Próximos passos

- [ ] Registrar neste README os resultados com o dataset completo
- [ ] Busca de hiperparâmetros
- [ ] Permutation importance ou SHAP
- [ ] CV temporal para o cenário `--temporal`
