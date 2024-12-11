### **Análise de Resultados do Modelo**

Os resultados obtidos com o modelo de regressão logística otimizado apresentaram desempenho satisfatório e alinhado às expectativas do projeto. A acurácia inicial do modelo foi de **87,4%**, enquanto o modelo otimizado, após ajustes de hiperparâmetros, alcançou uma acurácia de **90,5% no conjunto de teste**. Esses valores foram obtidos diretamente das saídas do código relacionadas à avaliação do modelo nos blocos **"Treinamento e Avaliação do Modelo"** e **"Otimização de Hiperparâmetros"**. Além disso, a curva ROC gerada no bloco **"Avaliação Avançada (Curva ROC)"** revelou uma AUC de **0,90**, evidenciando a capacidade do modelo de distinguir sentimentos positivos e negativos.

Um ponto de atenção é a representatividade do dataset. Apesar de os dados utilizados serem úteis para a tarefa, a exclusão de avaliações neutras e o foco em sentimentos extremos (bloco **"Análise e Limpeza de Dados"**) podem limitar o modelo em cenários onde interpretações mais sutis sejam necessárias. Além disso, atributos como `compra verificada` ou `votos úteis`, que foram descartados neste projeto, poderiam ser explorados em versões futuras para refinar os resultados. Essas limitações foram observadas durante a etapa de análise descritiva e limpeza.

Outro aspecto relevante é a simplicidade e interpretabilidade do modelo escolhido. A regressão logística, implementada no bloco **"Treinamento e Avaliação do Modelo"**, mostrou-se uma baseline robusta. Contudo, a adoção de modelos mais complexos, como SVM ou Random Forest, poderia ser investigada, especialmente se os atributos descartados fossem considerados. No entanto, a introdução de maior complexidade deve ser equilibrada com a necessidade de interpretabilidade e o custo computacional.

### **Conclusão**

Este projeto demonstrou como **machine learning** pode ser aplicado para resolver problemas de classificação sentimental, fornecendo uma solução escalável e eficiente para análises de sentimento em e-commerce. O pipeline, implementado no bloco **"Implementação com Pipeline"**, é completo e reproduzível, abrangendo desde o tratamento de dados até a avaliação do modelo e a geração de resultados. Apesar dos bons resultados, há oportunidades de melhoria, como a exploração de atributos adicionais e o uso de modelos mais avançados.

Em resumo, o trabalho reafirma a importância de uma abordagem estruturada e iterativa em ciência de dados, permitindo que os insights gerados contribuam para a tomada de decisão em cenários reais. Com os ajustes sugeridos, o projeto pode ser expandido para atender a demandas mais complexas e abrangentes.










