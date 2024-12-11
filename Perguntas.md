
## **Perguntas para o Checklist**

### **Sobre os Dados**
1. O dataset utilizado contém informações suficientes para resolver o problema?
2. Houve a necessidade de tratar valores ausentes ou inconsistências nos dados? Se sim, como isso foi feito?
3. Os dados são representativos do problema que queremos resolver (classificação sentimental)?

### **Sobre a Preparação dos Dados**
4. Quais critérios foram usados para selecionar as features relevantes para o modelo?
5. A divisão entre treino e teste foi realizada de forma estratificada? Por quê?
6. Houve alguma transformação ou normalização de dados aplicada antes da modelagem?

### **Sobre o Modelo**
7. Por que a Regressão Logística foi escolhida como modelo inicial?
8. Quais foram os hiperparâmetros ajustados durante a otimização do modelo?
9. Quais métricas foram utilizadas para avaliar o desempenho do modelo, e por quê?

### **Sobre os Resultados**
10. Qual foi o desempenho inicial do modelo (baseline) e como ele se compara com o modelo otimizado?
11. Houve sinais de overfitting ou underfitting no modelo final?
12. O modelo apresentou bons resultados em novos dados (conjunto de teste)?

### **Sobre a Análise Final**
13. As premissas definidas inicialmente foram confirmadas pelos resultados do modelo?
14. Quais foram os principais achados durante a análise dos resultados?
15. Existem pontos de melhoria ou limitações que deveriam ser abordados em trabalhos futuros?

### **Sobre a Implementação**
16. O pipeline criado pode ser facilmente reutilizado com novos dados?
17. O modelo e o pipeline foram salvos corretamente para uso futuro?
18. A execução do notebook está livre de erros e pode ser reproduzida por outra pessoa?

### **Sobre a Documentação**
19. Cada etapa do código foi bem explicada e está alinhada com o problema?
20. As decisões tomadas no código foram justificadas de forma clara e objetiva?
