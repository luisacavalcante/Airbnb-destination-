Project to identify users that are not yet sure where to travel yet.

For that, I used the dataset: https://www.kaggle.com/competitions/airbnb-recruiting-new-user-bookings/data

Before classification, I did a sequence of data treatments, creating and editing features to the main goal of the project.

To the classification I used 3 algorithms: Random Forest, KNN and Naive Bayes.

Then, using techniques of explainable AI, I highlighted the features or users with more uncertainty.

## Mestrado: estrutura inicial de experimentos

Foi adicionada uma base inicial para organizar os novos experimentos de mestrado com:

- 30 bases de dados
- comparação entre modelos individuais (pool de 10 ou 20)
- ensemble simples
- combinação majoritária
- plugin (meta-modelo)
- reject option

Arquivos principais:

- `src/mestrado_pipeline.py`
- `docs/plano_inicial_mestrado.md`

Exemplo de execução:

```bash
python src/mestrado_pipeline.py \
  --datasets data/base_01.csv data/base_02.csv data/base_03.csv \
  --target classe \
  --pool-size 20 \
  --reject-threshold 0.60 \
  --output results/benchmark.json
```
