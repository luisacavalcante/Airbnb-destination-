# Plano inicial para o mestrado (30 bases + ensembles + reject option)

## 1) Organização sugerida

```text
.
├── docs/
│   └── plano_inicial_mestrado.md
├── src/
│   └── mestrado_pipeline.py
├── results/
│   └── benchmark.json  # gerado automaticamente
└── data/
    ├── base_01.csv
    ├── base_02.csv
    └── ... base_30.csv
```

## 2) Objetivo experimental

Comparar em **30 bases**:

1. **Modelos individuais** (pool de 10 ou 20 modelos)
2. **Ensemble simples** (média das probabilidades)
3. **Combinação majoritária** (votação)
4. **Plugin** (meta-modelo treinado com saída dos modelos base)

Tudo com **reject option** (não decidir quando a confiança é baixa).

## 3) Estratégia de avaliação

Para cada base:

- Split em treino/validação/teste (60/20/20)
- Treinar todos os modelos base
- Medir individualmente com e sem rejeição
- Medir ensemble simples, majoritário e plugin
- Registrar:
  - `accuracy`
  - `f1_macro`
  - `reject_rate`

Depois consolidar as 30 bases com média e desvio padrão por método.

## 4) Como rodar (primeiro experimento)

Exemplo com 3 bases (substitua por 30):

```bash
python src/mestrado_pipeline.py \
  --datasets data/base_01.csv data/base_02.csv data/base_03.csv \
  --target classe \
  --pool-size 20 \
  --reject-threshold 0.60 \
  --output results/benchmark.json
```

## 5) Próximos passos recomendados

- Adicionar avaliação por fold (CV estratificada) para reduzir variância.
- Adicionar métricas específicas para rejeição (coverage-risk curve).
- Salvar tabela consolidada por base em CSV.
- Incluir testes automatizados para funções de votação e rejeição.
